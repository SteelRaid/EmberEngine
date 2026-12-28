"""Area-light LTC shading + soft shadows for Ashen Easy (wave 6).

Rect/disk area lights used to be a Lambertian point approximation
(``power*cos(emit)/(pi*d^2)``) with no shadow at all. This module is the
real thing, in the Heitz et al. 2016 sense (Linearly Transformed Cosines):

    from area_ltc import ltc_shade, area_visibility
    rgb = ltc_shade(point, normal, view, albedo, light,
                    roughness=0.4, metallic=0.0, visibility=0.7)

``light`` is duck-typed like everywhere in ashen_easy: a ``lights.AreaLight``,
a dict spec (position/direction-or-target/width/height/shape/power/color),
or a normalized dict from ``multilight.normalize_lights``. ``power`` keeps
its old meaning (total emitted power; radiance L = power / light area), so
far-field diffuse matches the old approximation exactly and existing rigs
do not change exposure -- near-field shape, elongated specular highlights
and horizon clipping are what LTC adds.

How it works: diffuse is the analytic clamped-cosine polygon integral
(edge integral, exact -- validated against quadrature to 1e-6). Specular
is GGX (alpha = roughness^2, Smith G, Schlick F) fitted offline to an LTC
matrix per (roughness, view angle); the 16x16 table below was fitted by
``fit_ltc_table()`` in this file (importance-sampled L3 fit; median
rel. L2 lobe error 0.019, mean 0.055, worst 0.69 at the extreme
grazing edge cos_view=0.02 where LTC is known to struggle) -- it is
our own fit, not a copied texture. Amplitude A = integral of BRDF*cos (F=1) and C = the same
weighted by (1-v.h)^5, so Schlick is F0*A + (1-F0)*C exactly.

Shadows: the GL path (``multilight`` + ``shadow_atlas``, shadows=True)
gives each area light one atlas tile from its centre and does PCSS
(blocker search -> penumbra width from light size and blocker/receiver
depths -> PCF), so penumbrae widen with light size and occluder distance
and harden at contact. ``area_visibility()`` here is the CPU ground
truth: stratified samples over the light face, ray-tested against
sphere/box occluders. ``pcss_radius_texels()`` mirrors the GLSL maths.

Honest limits:
- One-sided emission: receivers behind the light plane get nothing
  (no two-sided softbox). Disk = area-matched octagon for LTC.
- Roughness is clamped to the table range 0.05..1; below 0.05 the
  highlight stops narrowing (mirror-sharp area reflections need more).
- PCSS is an approximation of the sampled visibility: one centre depth
  map, so very large lights close to occluders can leak at grazing
  angles. CPU ``area_visibility`` does not have that error.
- No textured/IES area lights; uniform radiance only.
Stdlib only at runtime; numpy+scipy only for ``fit_ltc_table()``.
"""
from __future__ import annotations

import math
import struct

__all__ = [
    "TABLE_SIZE", "ROUGH_MIN", "THETA_MAX", "LTC_MAT_UNIT", "LTC_AMP_UNIT",
    "area_frame", "area_corners", "polygon_integral", "ltc_lookup",
    "ltc_shade", "ltc_components", "rect_quadrature", "ggx_brdf_cos",
    "area_visibility", "linear_depth", "pcss_radius_texels",
    "ltc_texture_bytes", "create_ltc_textures", "bind_ltc_textures",
    "fit_ltc_table", "cheat_sheet", "textured_area_shade",
    "sample_area_light", "barn_door_factor", "grid_factor",
    "portal_sampling_weight", "AREA_SHAPES",
]

TABLE_SIZE = 16
ROUGH_MIN = 0.05
THETA_MAX = math.acos(0.02)     # view-angle axis: theta uniform 0..~88.9deg
# Core PBR units: 0 shadow, 1 mirror, 2 slope, 3 albedo, 4 emissive,
# 5 normal, 6 ao, 7 alpha, 8 scene, 9 shadow_min (core early-out;
# binding LTC there got clobbered every render -> black facets),
# 10 free, shadow atlas 11, LTC 12+13.
LTC_MAT_UNIT = 12
LTC_AMP_UNIT = 13

# _TABLE[rough_i][cosv_i] = (a, b, c, d, A, C): Minv = [[a,0,b],[0,c,0],
# [d,0,1]] in the frame x=toward view azimuth, z=normal; A/C amplitudes
# (already scaled by the hemisphere-renormalisation k, see fit_ltc_table).
_TABLE = (
    ((200, -3.38001e-08, 200, 1.21589e-05, 0.999994, 5.62739e-09), (200.214, 20.7735, 202.369, -0.114133, 0.999993, 7.03869e-09), (197.765, 41.4853, 206.468, -0.154152, 0.999994, 1.70125e-08), (194.235, 62.2525, 214.186, -0.221313, 0.999994, 2.77355e-07), (191.088, 83.8593, 227.89, -0.317755, 0.999994, 4.34837e-06), (189.712, 107.85, 251.023, -0.448757, 0.999994, 3.83831e-05), (184.57, 131.854, 278.765, -0.551274, 0.999994, 0.00022537), (178.885, 158.07, 318.56, -0.670864, 0.999994, 0.000991539), (173.236, 188.318, 377.948, -0.818479, 0.999993, 0.00351988), (167.46, 224.764, 469.139, -1.0026, 0.999992, 0.0105801), (160.445, 269.531, 613.231, -1.22992, 0.999992, 0.0278308), (45.7267, 98.7719, 259.105, -0.13678, 0.99997, 0.0655923), (41.9761, 122.475, 399.36, -0.341603, 0.999986, 0.14094), (20.0858, 87.033, 397.288, -0.227626, 1.00004, 0.27976), (9.16591, 73.875, 604.886, -0.251133, 1.0002, 0.518234), (0.135335, 6.62154, 247.026, -0.00210146, 0.726611, 0.653368)),
    ((170.066, -1.07577e-09, 170.066, 7.50005e-07, 0.999991, 7.7761e-09), (170.339, 17.6738, 172.173, -0.119409, 0.999991, 9.72721e-09), (168.22, 35.2874, 175.622, -0.155752, 0.999991, 2.18319e-08), (165.184, 52.9415, 182.151, -0.221721, 0.999991, 2.8869e-07), (162.479, 71.304, 193.771, -0.317619, 0.999991, 4.382e-06), (161.164, 91.6205, 213.249, -0.446665, 0.999992, 3.8491e-05), (156.484, 111.79, 236.345, -0.545545, 0.999992, 0.00022569), (151.31, 133.703, 269.454, -0.661375, 0.999992, 0.000992367), (146.097, 158.816, 318.74, -0.804206, 0.999991, 0.00352172), (140.661, 188.794, 394.061, -0.981309, 0.999989, 0.0105835), (133.973, 225.061, 512.051, -1.19704, 0.999988, 0.0278359), (74.2691, 160.429, 420.824, -0.682569, 0.999978, 0.0655976), (33.1964, 96.8548, 315.823, -0.293708, 0.99997, 0.140931), (31.7331, 137.505, 627.655, -0.620949, 1.00011, 0.279734), (3.56975, 28.7518, 235.557, -0.0477293, 1.00024, 0.518086), (0.135335, 6.59443, 215.109, -0.0019485, 0.638011, 0.572606)),
    ((111.755, -2.34923e-08, 111.755, 4.79823e-06, 0.99998, 1.79411e-08), (111.95, 11.6156, 113.154, -0.120726, 0.999979, 2.24602e-08), (110.521, 23.1837, 115.383, -0.154797, 0.999979, 4.46455e-08), (108.453, 34.7589, 119.591, -0.218826, 0.99998, 3.41937e-07), (106.574, 46.7697, 127.099, -0.312881, 0.99998, 4.53697e-06), (105.534, 59.9948, 139.64, -0.438934, 0.999981, 3.89781e-05), (101.975, 72.8483, 154.016, -0.529362, 0.999981, 0.000227118), (97.975, 86.5731, 174.473, -0.635137, 0.999982, 0.000996021), (93.7741, 101.936, 204.583, -0.764138, 0.999982, 0.00352975), (76.0425, 102.06, 213.025, -0.675162, 0.999974, 0.0105984), (59.5087, 99.9621, 227.433, -0.616175, 0.99996, 0.0278579), (44.7033, 96.5568, 253.281, -0.586242, 0.999941, 0.0656168), (27.3144, 79.685, 259.833, -0.454085, 0.999925, 0.140904), (20.2188, 87.5937, 399.828, -0.594961, 1.00016, 0.279554), (4.50961, 36.3053, 297.322, -0.206076, 1.0005, 0.517463), (0.135335, 6.45838, 150.751, -0.00225137, 0.469898, 0.41812)),
    ((64.5675, 1.20707e-10, 64.5675, -1.27851e-08, 0.999939, 5.321e-08), (64.5657, 6.69909, 65.2607, -0.103486, 0.99994, 6.67033e-08), (64.7037, 13.573, 67.5507, -0.220265, 0.999941, 1.23927e-07), (63.3381, 20.2994, 69.8419, -0.25493, 0.99994, 5.24795e-07), (62.2848, 27.3329, 74.278, -0.342737, 0.999941, 5.05208e-06), (60.9009, 34.6204, 80.5809, -0.43629, 0.999942, 4.0538e-05), (58.3785, 41.7027, 88.1683, -0.511696, 0.999943, 0.000231558), (55.4801, 49.0213, 98.794, -0.599944, 0.999944, 0.00100716), (47.2535, 51.3616, 103.083, -0.548783, 0.999936, 0.00355377), (44.4263, 59.6212, 124.444, -0.690974, 0.999939, 0.0106424), (40.7917, 68.5151, 155.88, -0.841933, 0.999937, 0.0279232), (28.2421, 60.9894, 159.98, -0.684115, 0.999878, 0.0656752), (14.3053, 41.7124, 136.028, -0.379214, 0.999729, 0.140826), (6.56619, 28.409, 129.733, -0.232825, 0.999841, 0.278938), (1.69545, 13.5821, 111.5, -0.0891179, 0.994518, 0.5117), (0.135335, 5.98901, 94.1052, -0.0027662, 0.326985, 0.283371)),
    ((36.1838, -2.0306e-10, 36.1838, 6.43638e-09, 0.999805, 1.6606e-07), (36.1781, 3.75368, 36.5675, -0.102229, 0.999807, 2.08404e-07), (36.1499, 7.5831, 37.7402, -0.205105, 0.99981, 3.78279e-07), (36.0294, 11.5472, 39.7295, -0.30581, 0.999813, 1.10489e-06), (35.6832, 15.6589, 42.5533, -0.401224, 0.999818, 6.63114e-06), (34.9272, 19.8542, 46.2111, -0.487604, 0.999822, 4.51181e-05), (32.8261, 23.4467, 49.5713, -0.518055, 0.999817, 0.00024412), (30.6206, 27.0513, 54.5176, -0.573576, 0.999815, 0.00103774), (28.1139, 30.5521, 61.3168, -0.639158, 0.999815, 0.00361815), (23.5534, 31.5982, 65.9543, -0.613167, 0.999791, 0.0107564), (18.0806, 30.3501, 69.0574, -0.540928, 0.999738, 0.0280805), (12.5149, 26.999, 70.8373, -0.443338, 0.999612, 0.065791), (7.57349, 22.0456, 71.9231, -0.338221, 0.999163, 0.140536), (3.71876, 16.0311, 73.2772, -0.235685, 0.99744, 0.276591), (0.684306, 5.36839, 44.8555, -0.0269804, 0.98967, 0.502401), (0.135335, 4.89544, 57.3041, -0.00343683, 0.262492, 0.213531)),
    ((20.6678, 2.60877e-10, 20.6678, -1.79505e-08, 0.999392, 4.92532e-07), (20.6657, 2.14416, 20.888, -0.102743, 0.999397, 6.19001e-07), (20.6449, 4.3305, 21.5525, -0.204201, 0.999405, 1.11767e-06), (20.5592, 6.58863, 22.6689, -0.302314, 0.999416, 2.77591e-06), (20.3249, 8.91801, 24.2348, -0.393584, 0.999426, 1.10299e-05), (19.859, 11.2865, 26.2693, -0.477155, 0.999436, 5.73074e-05), (18.9946, 13.5633, 28.6751, -0.542809, 0.999436, 0.000276192), (17.6328, 15.5704, 31.3792, -0.587039, 0.999422, 0.00111316), (15.6311, 16.9742, 34.0678, -0.596949, 0.999381, 0.00377189), (13.04, 17.4744, 36.4778, -0.570366, 0.999295, 0.011019), (10.1094, 16.9406, 38.5548, -0.515332, 0.998987, 0.0283914), (7.10302, 15.2812, 40.1127, -0.435313, 0.998509, 0.0658666), (4.36718, 12.6493, 41.3111, -0.341475, 0.997405, 0.139471), (2.12484, 9.06038, 41.5137, -0.228455, 0.986537, 0.269357), (0.351366, 2.5755, 22.8856, -0.0055971, 0.985, 0.483287), (0.135335, 3.3867, 36.0314, -0.00453853, 0.276964, 0.200719)),
    ((12.2618, 5.41051e-10, 12.2618, -8.12499e-09, 0.998224, 1.33293e-06), (12.2597, 1.27193, 12.3914, -0.102065, 0.998235, 1.68025e-06), (12.2469, 2.56868, 12.7843, -0.203582, 0.998257, 3.04225e-06), (12.1939, 3.90701, 13.4427, -0.301133, 0.998285, 7.09952e-06), (12.0527, 5.28653, 14.3661, -0.391934, 0.998311, 2.20362e-05), (11.7623, 6.68101, 15.55, -0.472818, 0.998325, 8.63126e-05), (11.244, 8.02187, 16.9595, -0.537586, 0.998309, 0.000348648), (10.4261, 9.19447, 18.5298, -0.579847, 0.998186, 0.00127137), (9.25703, 10.0328, 20.1372, -0.592138, 0.998015, 0.00407689), (7.75388, 10.3601, 21.6308, -0.570336, 0.997724, 0.0115073), (6.03786, 10.0718, 22.9334, -0.518415, 0.996926, 0.0289276), (4.27208, 9.12262, 23.9728, -0.441287, 0.995273, 0.0657661), (2.69593, 7.70808, 25.2162, -0.357552, 0.987349, 0.135733), (0.896485, 3.65226, 17.1967, -0.079805, 0.959857, 0.25209), (0.233294, 1.44961, 14.2858, -0.00209498, 0.967958, 0.439594), (0.135335, 2.027, 22.9668, -0.00544395, 0.364408, 0.222379)),
    ((7.59055, 4.73707e-10, 7.59055, -1.27908e-08, 0.99519, 3.30715e-06), (7.58865, 0.787138, 7.66983, -0.10107, 0.995211, 4.19438e-06), (7.57772, 1.58877, 7.90875, -0.200793, 0.995242, 7.59111e-06), (7.54271, 2.41531, 8.31141, -0.297726, 0.995257, 1.6674e-05), (7.45019, 3.26455, 8.87219, -0.386764, 0.995285, 4.52032e-05), (7.26423, 4.11974, 9.58878, -0.465669, 0.995278, 0.000144066), (6.94231, 4.94157, 10.4475, -0.529891, 0.995193, 0.000485661), (6.44154, 5.66158, 11.4105, -0.572688, 0.994876, 0.00156234), (5.73381, 6.18381, 12.4132, -0.587426, 0.994281, 0.00460404), (4.84037, 6.42048, 13.4089, -0.573105, 0.992982, 0.0122405), (3.82048, 6.30313, 14.3603, -0.530889, 0.990239, 0.0294475), (2.76481, 5.8016, 15.2571, -0.462921, 0.982426, 0.0642092), (1.50432, 4.13998, 13.6139, -0.255627, 0.953838, 0.125406), (0.515342, 1.86636, 9.43578, -0.0285936, 0.933781, 0.22529), (0.198029, 0.906058, 9.70305, -0.00116662, 0.938214, 0.367701), (0.135335, 0.878959, 15.5503, -0.00513955, 0.634905, 0.309539)),
    ((4.9003, -9.6721e-10, 4.9003, 5.8568e-09, 0.987612, 7.02837e-06), (4.89812, 0.507537, 4.94989, -0.0985194, 0.987644, 8.91627e-06), (4.8881, 1.02348, 5.0994, -0.195839, 0.987716, 1.62443e-05), (4.86059, 1.5535, 5.35007, -0.289847, 0.987801, 3.59372e-05), (4.79671, 2.09602, 5.70008, -0.376563, 0.987749, 8.9157e-05), (4.67254, 2.63917, 6.14492, -0.45269, 0.987589, 0.000246938), (4.46723, 3.16178, 6.68657, -0.516692, 0.987046, 0.000706376), (4.15317, 3.6211, 7.29966, -0.560628, 0.986002, 0.00198999), (3.71684, 3.96284, 7.95587, -0.57911, 0.983913, 0.0052837), (3.15494, 4.11479, 8.59407, -0.56422, 0.979775, 0.012965), (2.46716, 3.96355, 9.03156, -0.497987, 0.970105, 0.0290915), (1.62542, 3.24449, 8.56447, -0.329483, 0.946818, 0.0591393), (0.810706, 1.98764, 6.85044, -0.100769, 0.912422, 0.108743), (0.40661, 1.20066, 6.31341, -0.0207718, 0.889273, 0.183219), (0.217562, 0.68418, 6.97641, -0.00384572, 0.88593, 0.275715), (0.159191, 0.14686, 11.566, -0.00169344, 1.14577, 0.425128)),
    ((3.29507, -7.00483e-10, 3.29507, 1.02857e-08, 0.970351, 1.36762e-05), (3.29164, 0.33921, 3.32548, -0.091345, 0.970414, 1.74437e-05), (3.2807, 0.683038, 3.41861, -0.183247, 0.970429, 3.1149e-05), (3.25595, 1.03362, 3.57447, -0.271276, 0.970306, 6.6816e-05), (3.20541, 1.38845, 3.78962, -0.350968, 0.969824, 0.000157017), (3.11637, 1.74012, 4.063, -0.420965, 0.968863, 0.000390244), (2.97142, 2.07159, 4.39193, -0.477226, 0.9671, 0.000988291), (2.74888, 2.34723, 4.74287, -0.507427, 0.96385, 0.00245787), (2.42905, 2.51231, 5.05643, -0.498051, 0.95761, 0.00583918), (2.00109, 2.49037, 5.22175, -0.433709, 0.946161, 0.0129847), (1.48368, 2.20506, 5.08081, -0.305704, 0.925951, 0.0266561), (0.981753, 1.71654, 4.68873, -0.159016, 0.898514, 0.0502432), (0.617194, 1.23877, 4.40815, -0.0626821, 0.871507, 0.086964), (0.40529, 0.909086, 4.49759, -0.0266198, 0.842973, 0.135958), (0.290727, 0.670314, 5.11481, -0.0154803, 0.819387, 0.187918), (0.248062, 0.409023, 7.3245, -0.0101803, 0.853658, 0.230946)),
    ((2.31025, -2.40603e-09, 2.31025, 5.06499e-09, 0.933879, 2.36276e-05), (2.3052, 0.231473, 2.3272, -0.0741098, 0.933813, 2.97303e-05), (2.29053, 0.46464, 2.37972, -0.150188, 0.933336, 5.19993e-05), (2.26266, 0.698231, 2.46655, -0.221814, 0.932465, 0.000107215), (2.21465, 0.928455, 2.58382, -0.284271, 0.930819, 0.000237067), (2.13625, 1.14739, 2.72771, -0.334241, 0.927993, 0.000539813), (2.01376, 1.33783, 2.88801, -0.364191, 0.923339, 0.00122838), (1.83818, 1.47383, 3.03486, -0.364281, 0.91594, 0.00273262), (1.60251, 1.52113, 3.12818, -0.325523, 0.904133, 0.00582357), (1.32595, 1.4661, 3.15443, -0.258388, 0.888126, 0.0117344), (1.03815, 1.31213, 3.11409, -0.175855, 0.868051, 0.0221341), (0.786995, 1.11403, 3.07584, -0.106497, 0.846249, 0.0388709), (0.598479, 0.927112, 3.10894, -0.0635898, 0.826016, 0.063249), (0.472945, 0.77576, 3.26973, -0.0422962, 0.810108, 0.0946013), (0.404049, 0.657761, 3.67831, -0.033643, 0.806108, 0.128932), (0.365149, 0.637648, 4.82976, -0.0243418, 0.627305, 0.119526)),
    ((1.6971, 3.87879e-09, 1.6971, -2.40109e-08, 0.865051, 3.5052e-05), (1.69201, 0.157462, 1.70552, -0.0524044, 0.864708, 4.34983e-05), (1.67651, 0.31389, 1.73083, -0.104077, 0.863632, 7.36589e-05), (1.64984, 0.467907, 1.7732, -0.153841, 0.861627, 0.000144462), (1.6075, 0.614847, 1.82972, -0.195379, 0.858455, 0.000298905), (1.54498, 0.74927, 1.89887, -0.226641, 0.853744, 0.000626223), (1.45524, 0.858415, 1.97133, -0.239228, 0.847064, 0.00129714), (1.34062, 0.934068, 2.03683, -0.233459, 0.838014, 0.00261802), (1.20592, 0.970441, 2.09028, -0.212718, 0.826878, 0.0050829), (1.0556, 0.959698, 2.12427, -0.176967, 0.813748, 0.00940989), (0.906375, 0.912455, 2.15131, -0.138575, 0.800364, 0.0165164), (0.77208, 0.841817, 2.1863, -0.104872, 0.789181, 0.027395), (0.66428, 0.764102, 2.25552, -0.0808849, 0.782865, 0.0428134), (0.58813, 0.68679, 2.3875, -0.0650856, 0.785441, 0.0628996), (0.547665, 0.615493, 2.62832, -0.0574049, 0.801927, 0.0864729), (0.504031, 0.592184, 3.10784, -0.0330608, 0.669024, 0.0876824)),
    ((1.31672, -5.78252e-10, 1.31672, -8.39141e-09, 0.754305, 4.45609e-05), (1.31295, 0.103138, 1.32054, -0.0331381, 0.753939, 5.40437e-05), (1.30162, 0.204917, 1.33213, -0.0658671, 0.75279, 8.73816e-05), (1.28205, 0.303257, 1.35117, -0.096088, 0.750812, 0.000161335), (1.25309, 0.395839, 1.37714, -0.122107, 0.747979, 0.000311418), (1.21332, 0.479119, 1.40871, -0.141297, 0.744282, 0.000603746), (1.16208, 0.549038, 1.44381, -0.151686, 0.739643, 0.00115351), (1.10142, 0.603519, 1.47888, -0.154326, 0.734601, 0.00214885), (1.03282, 0.639861, 1.51114, -0.148805, 0.729394, 0.00387302), (0.960414, 0.658742, 1.54282, -0.139329, 0.725265, 0.00672615), (0.886536, 0.657774, 1.57286, -0.124528, 0.723213, 0.0112115), (0.817149, 0.640652, 1.60739, -0.108485, 0.725021, 0.0179093), (0.758848, 0.612107, 1.65524, -0.0948656, 0.733461, 0.0274104), (0.715828, 0.575084, 1.72527, -0.0832522, 0.750185, 0.0400746), (0.693316, 0.533928, 1.82364, -0.0752916, 0.778048, 0.0557616), (0.658569, 0.499409, 1.96244, -0.0410231, 0.729252, 0.0650741)),
    ((1.08754, -9.32193e-09, 1.08754, 1.31362e-08, 0.607397, 4.76092e-05), (1.08543, 0.060893, 1.08916, -0.0189153, 0.60741, 5.64227e-05), (1.07912, 0.120617, 1.09399, -0.0371502, 0.607433, 8.65136e-05), (1.06846, 0.177994, 1.10191, -0.053981, 0.607527, 0.000150045), (1.05338, 0.231925, 1.11271, -0.0689651, 0.607822, 0.000270927), (1.03403, 0.281297, 1.12631, -0.0816208, 0.608467, 0.000490895), (1.01021, 0.324356, 1.14188, -0.0904172, 0.609767, 0.000878109), (0.983315, 0.361158, 1.15931, -0.0970137, 0.612088, 0.00153844), (0.953461, 0.389874, 1.17666, -0.0995464, 0.615944, 0.00262763), (0.922293, 0.410681, 1.19446, -0.0999929, 0.622213, 0.0043649), (0.890639, 0.422274, 1.21249, -0.0972427, 0.631677, 0.00704034), (0.860324, 0.424672, 1.23157, -0.0923053, 0.645342, 0.0110157), (0.833525, 0.41811, 1.25198, -0.0855416, 0.664643, 0.0167033), (0.812175, 0.403166, 1.27427, -0.0771952, 0.690938, 0.024511), (0.798529, 0.380522, 1.29761, -0.067238, 0.725536, 0.034675), (0.776081, 0.350272, 1.30787, -0.0359921, 0.74005, 0.0451547)),
    ((0.956178, 2.24566e-09, 0.956178, -2.1008e-09, 0.448726, 4.3032e-05), (0.95543, 0.0268564, 0.956743, -0.00840638, 0.44927, 4.9856e-05), (0.953196, 0.0531721, 0.958415, -0.0164627, 0.450916, 7.26559e-05), (0.949498, 0.0784969, 0.961135, -0.024002, 0.453738, 0.000118777), (0.944367, 0.10235, 0.964802, -0.0307774, 0.457838, 0.000202283), (0.937966, 0.124487, 0.969391, -0.0369623, 0.4634, 0.000346755), (0.930365, 0.144406, 0.974775, -0.0420733, 0.470616, 0.000589525), (0.921681, 0.161801, 0.980768, -0.0460849, 0.479819, 0.000987466), (0.912233, 0.176644, 0.987252, -0.0495115, 0.491402, 0.00162523), (0.902108, 0.18817, 0.993992, -0.0511797, 0.50569, 0.00262241), (0.891817, 0.19653, 1.00092, -0.052164, 0.523435, 0.00414698), (0.881881, 0.200919, 1.00765, -0.0517068, 0.545269, 0.00642377), (0.872458, 0.200519, 1.01354, -0.0484147, 0.571968, 0.00973989), (0.86452, 0.196027, 1.01851, -0.0444701, 0.604831, 0.0144496), (0.858011, 0.186327, 1.02132, -0.0375678, 0.645098, 0.0209261), (0.852394, 0.173541, 1.02272, -0.0261455, 0.688, 0.0292284)),
    ((0.886636, -1.31759e-09, 0.886636, 2.25854e-10, 0.306853, 3.36476e-05), (0.886644, -8.0604e-06, 0.886642, 1.40364e-06, 0.307672, 3.8218e-05), (0.886658, -5.85602e-06, 0.886654, -7.84456e-06, 0.310155, 5.32742e-05), (0.886671, -4.65493e-06, 0.886668, -2.05208e-06, 0.314351, 8.28028e-05), (0.886675, 6.60424e-06, 0.886675, -7.68201e-06, 0.320355, 0.000134384), (0.886667, -7.1322e-06, 0.886662, 3.78666e-06, 0.328301, 0.000220449), (0.886672, -9.72665e-06, 0.886663, 4.69669e-06, 0.338374, 0.00036049), (0.886673, -3.02925e-06, 0.886672, 1.34675e-05, 0.350818, 0.000584249), (0.886662, 9.67991e-06, 0.886674, 2.2193e-06, 0.365951, 0.000936449), (0.886652, 7.61602e-06, 0.886668, -6.80105e-07, 0.38418, 0.00148313), (0.886664, -4.19059e-06, 0.886662, -1.64671e-06, 0.406026, 0.00232037), (0.886672, -6.55377e-06, 0.886665, 3.68747e-06, 0.432159, 0.00358664), (0.886661, 4.26288e-06, 0.886666, -9.09583e-06, 0.463457, 0.00548369), (0.88668, -8.98251e-06, 0.886665, 1.16233e-05, 0.501053, 0.00829027), (0.88667, -6.14296e-06, 0.886669, 1.55412e-05, 0.54645, 0.0123974), (0.886647, -7.51742e-06, 0.886651, 1.29569e-05, 0.601692, 0.0183377)),
)


# ------------------------------------------------------------------ helpers
def _vec(value, name):
    try:
        x, y, z = (float(v) for v in value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be three numbers, got {value!r}.") from None
    if not all(math.isfinite(v) for v in (x, y, z)):
        raise ValueError(f"{name} must be finite, got {value!r}.")
    return (x, y, z)


def _sub(a, b): return (a[0] - b[0], a[1] - b[1], a[2] - b[2])
def _add(a, b): return (a[0] + b[0], a[1] + b[1], a[2] + b[2])
def _scale(a, s): return (a[0] * s, a[1] * s, a[2] * s)
def _dot(a, b): return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0])
def _len(a): return math.sqrt(_dot(a, a))


def _unit(a, name="direction"):
    n = _len(a)
    if n < 1e-12:
        raise ValueError(f"{name} must have nonzero length, got {a!r}.")
    return _scale(a, 1.0 / n)


def _get(light, name, default=None):
    if isinstance(light, dict):
        return light.get(name, default)
    return getattr(light, name, default)


def _light_spec(light):
    """Duck-typed area light -> plain dict (position, emission dir, size...)."""
    kind = str(_get(light, "kind", None) or _get(light, "type", "area")).lower()
    if kind not in ("area", "softbox", "rect"):
        raise ValueError(f"ltc_shade needs an area light, got kind {kind!r}. "
                         "Fix: lights.area(...) or {'type': 'area', ...}.")
    position = _vec(_get(light, "position", (0, -4, 4)), "area position")
    direction = _get(light, "direction")
    if direction is None:
        target = _vec(_get(light, "target", (0, 0, 0)), "area target")
        direction = _unit(_sub(target, position), "area aim")
    direction = _unit(_vec(direction, "area direction"), "area direction")
    width = float(_get(light, "width", 2.0))
    height = float(_get(light, "height", 1.0))
    if not (width > 0 and height > 0):
        raise ValueError(f"area width/height must be > 0, got {width}x{height}.")
    shape = str(_get(light, "shape", "rect")).lower()
    shape = {"rectangle": "rect", "circle": "disk"}.get(shape, shape)
    if shape not in AREA_SHAPES:
        raise ValueError(f"area shape must be one of {AREA_SHAPES}, "
                         f"got {shape!r}.")
    if shape == "square":
        height = width
    power = float(_get(light, "power", 60.0))
    rgb = _get(light, "rgb")
    if rgb is None:
        color = _get(light, "color")
        rgb = _vec(color, "area color") if isinstance(color, (list, tuple)) \
            else (1.0, 1.0, 1.0)
    rng = _get(light, "range")
    corners = _get(light, "corners")
    return {"name": str(_get(light, "name", "area")), "position": position,
            "direction": direction, "width": width, "height": height,
            "shape": shape, "power": power, "rgb": _vec(rgb, "area rgb"),
            "range": float(rng) if rng else 0.0,
            "corners": [tuple(c) for c in corners] if corners else None,
            "two_sided": bool(_get(light, "two_sided", False)),
            "spread_deg": float(_get(light, "spread_deg", 180.0) or 180.0),
            "is_portal": bool(_get(light, "is_portal", False)),
            "barn_door": _get(light, "barn_door"),
            "grid_angle_deg": _get(light, "grid_angle_deg"),
            "enabled": bool(_get(light, "enabled", True))}


AREA_SHAPES = ("rect", "square", "disk", "ellipse")


def area_frame(direction):
    """(right, up) spanning the light face for an emission direction.

    Deterministic (lights.py has no roll): width runs along ``right``,
    height along ``up``; a downward softbox has width along world X and
    height along world Y.
    """
    e = _unit(_vec(direction, "area direction"), "area direction")
    helper = (0.0, 0.0, 1.0) if abs(e[2]) < 0.9 else (0.0, 1.0, 0.0)
    right = _unit(_cross(e, helper), "area right")
    up = _cross(right, e)
    return right, up


def area_corners(light):
    """Polygon corners (world, metres): 4 for rect, 8 for disk.

    The disk octagon is scaled so its area equals the true disk area
    (radiance L = power/area then stays exact in the far field).
    """
    if isinstance(light, dict) and light.get("corners"):
        return [tuple(c) for c in light["corners"]]
    spec = _light_spec(light)
    if spec.get("corners"):
        return [tuple(c) for c in spec["corners"]]
    right, up = area_frame(spec["direction"])
    c = spec["position"]
    if spec["shape"] in ("disk", "ellipse"):
        k = math.sqrt(math.pi / (2.0 * math.sqrt(2.0)))
        a = spec["width"] / 2.0 * k
        b = (spec["width"] if spec["shape"] == "disk"
             else spec["height"]) / 2.0 * k
        return [_add(c, _add(_scale(right, a * math.cos(t)),
                             _scale(up, b * math.sin(t))))
                for t in (math.pi / 8 + i * math.pi / 4 for i in range(8))]
    hw, hh = spec["width"] / 2.0, spec["height"] / 2.0
    return [_add(c, _add(_scale(right, sx * hw), _scale(up, sy * hh)))
            for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]


def _light_area(spec):
    if spec["shape"] == "disk":
        return math.pi * (spec["width"] / 2.0) ** 2
    if spec["shape"] == "ellipse":
        return math.pi * spec["width"] / 2 * spec["height"] / 2
    return spec["width"] * spec["height"]


def _eff_height(spec):
    return spec["width"] if spec["shape"] == "disk" else spec["height"]


def _inside(spec, fx, fy):
    if spec["shape"] == "disk":
        return fx * fx + fy * fy <= 0.25
    if spec["shape"] == "ellipse":
        return (2 * fx) ** 2 + (2 * fy) ** 2 <= 1.0
    return True


def barn_door_factor(light, point):
    """Barn-door modifier: four flaps (left/right/top/bottom angles in
    degrees, 0=open flat... 90=closed) clip emission asymmetrically.
    ``light`` dict/object may carry barn_door={left:30,...}; returns
    0..1 smooth factor for a receiver point."""
    spec = _light_spec(light)
    doors = spec.get("barn_door")
    if not doors:
        return 1.0
    if not isinstance(doors, dict):
        raise ValueError("barn_door must be a dict like {'left': 30, 'top': 45}.")
    to_p = _sub(_vec(point, "point"), spec["position"])
    axial = _dot(to_p, spec["direction"])
    if axial <= 0:
        return 1.0 if spec["two_sided"] else 0.0
    right, up = area_frame(spec["direction"])
    # Emission half-angles shrink as a flap closes.
    def limit(side):
        ang = float(doors.get(side, 0.0))
        if not 0 <= ang <= 90:
            raise ValueError(f"barn_door {side} angle must be 0..90, got {ang}.")
        return math.tan(math.radians(90.0 - ang)) if ang < 90 else 0.0
    x, y = _dot(to_p, right) / axial, _dot(to_p, up) / axial
    f = 1.0
    for coord, pos_side, neg_side in ((x, "right", "left"), (y, "top", "bottom")):
        lim = limit(pos_side) if coord > 0 else limit(neg_side)
        # Smooth over 10% of the limit (flap edge penumbra).
        t = min(1.0, max(0.0, (lim - abs(coord)) / max(0.1 * lim, 1e-6) + 0.5)) \
            if lim > 0 else (1.0 if coord == 0 else 0.0)
        f *= t * t * (3 - 2 * t)
    return f


def grid_factor(light, point):
    """Honeycomb grid modifier: emission confined to grid_angle_deg
    (full angle) with a smooth shoulder; 1 when no grid fitted."""
    spec = _light_spec(light)
    ang = spec.get("grid_angle_deg")
    if not ang:
        return 1.0
    ang = float(ang)
    if not 1 <= ang <= 180:
        raise ValueError(f"grid_angle_deg must be 1..180, got {ang}.")
    to_p = _sub(_vec(point, "point"), spec["position"])
    d = _len(to_p)
    if d < 1e-12:
        return 1.0
    cosang = _dot(spec["direction"], _scale(to_p, 1.0 / d))
    if spec["two_sided"]:
        cosang = abs(cosang)
    half = math.radians(ang / 2)
    lo, hi = math.cos(half), math.cos(half * 0.85)
    t = min(1.0, max(0.0, (cosang - lo) / max(hi - lo, 1e-9)))
    return t * t * (3 - 2 * t)


def _modifier_factor(spec, point):
    """Spread + barn doors + grid, applied to LTC radiance."""
    f = 1.0
    spread = spec.get("spread_deg", 180.0)
    if spread < 180.0:
        to_p = _sub(point, spec["position"])
        d = _len(to_p)
        if d > 1e-12:
            cosang = _dot(spec["direction"], _scale(to_p, 1.0 / d))
            if spec["two_sided"]:
                cosang = abs(cosang)
            half = math.radians(spread / 2)
            lo, hi = math.cos(half), math.cos(half * 0.9)
            t = min(1.0, max(0.0, (cosang - lo) / max(hi - lo, 1e-9)))
            f *= t * t * (3 - 2 * t)
    if spec.get("barn_door"):
        f *= barn_door_factor(spec, point)
    if spec.get("grid_angle_deg"):
        f *= grid_factor(spec, point)
    return f


# ------------------------------------------------------------- LTC integral
def polygon_integral(points):
    """E = 2 * integral of clamped cosine over a polygon's solid angle.

    ``points`` are polygon vertices in tangent space (receiver at origin,
    normal +Z), any winding. Clipped to the horizon, then the analytic
    edge integral. Diffuse factor is E/(2*pi) (hemisphere -> 1);
    specular LTC uses the same E on Minv-transformed points.
    """
    poly = [tuple(p) for p in points]
    clipped = []
    for i in range(len(poly)):
        a, b = poly[i - 1], poly[i]
        a_in, b_in = a[2] >= 0.0, b[2] >= 0.0
        if b_in:
            if not a_in:
                t = a[2] / (a[2] - b[2])
                clipped.append(tuple(a[k] + (b[k] - a[k]) * t for k in range(3)))
            clipped.append(b)
        elif a_in:
            t = a[2] / (a[2] - b[2])
            clipped.append(tuple(a[k] + (b[k] - a[k]) * t for k in range(3)))
    if len(clipped) < 3:
        return 0.0
    v = [_unit(p, "polygon vertex") for p in clipped]
    total = 0.0
    for i in range(len(v)):
        a, b = v[i], v[(i + 1) % len(v)]
        cos_t = min(1.0, max(-1.0, _dot(a, b)))
        theta = math.acos(cos_t)
        if theta < 1e-7:
            continue
        total += theta * _cross(a, b)[2] / math.sin(theta)
    return abs(total)


def _rough_coord(roughness):
    r = min(1.0, max(ROUGH_MIN, float(roughness)))
    return math.sqrt((r - ROUGH_MIN) / (1.0 - ROUGH_MIN))


def _theta_coord(cos_view):
    theta = math.acos(min(1.0, max(0.02, float(cos_view))))
    return theta / THETA_MAX


def ltc_lookup(roughness, cos_view):
    """Bilinear table lookup -> (a, b, c, d, A, C). Same maths as GLSL
    LINEAR filtering of the two LTC textures."""
    if not _TABLE:
        raise RuntimeError("LTC table missing; run fit_ltc_table() to rebuild.")
    u = _theta_coord(cos_view) * (TABLE_SIZE - 1)
    w = _rough_coord(roughness) * (TABLE_SIZE - 1)
    u0, w0 = min(int(u), TABLE_SIZE - 2), min(int(w), TABLE_SIZE - 2)
    fu, fw = u - u0, w - w0
    out = []
    for k in range(6):
        lo = _TABLE[w0][u0][k] * (1 - fu) + _TABLE[w0][u0 + 1][k] * fu
        hi = _TABLE[w0 + 1][u0][k] * (1 - fu) + _TABLE[w0 + 1][u0 + 1][k] * fu
        out.append(lo * (1 - fw) + hi * fw)
    return tuple(out)


def ltc_components(point, normal, view_dir, light, roughness=0.55):
    """(diffuse_factor, specular_factor, F0-independent amplitudes).

    Returns dict with ``diffuse`` = E_diff/(2pi) in 0..1 (multiply by
    albedo * L * colour), ``specular`` = LTC integral I_spec, ``amp``
    = (A, C) so specular radiance = L * colour * (F0*A + (1-F0)*C) *
    I_spec, and ``radiance`` L = power/area (range cutoff applied).
    All zero when the receiver is behind the light plane.
    """
    spec = _light_spec(light)
    p = _vec(point, "point")
    n = _unit(_vec(normal, "normal"), "normal")
    v = _unit(_vec(view_dir, "view_dir"), "view_dir")
    zero = {"diffuse": 0.0, "specular": 0.0, "amp": (0.0, 0.0),
            "radiance": 0.0, "rgb": spec["rgb"]}
    if not spec["enabled"] or spec["power"] <= 0 or spec.get("is_portal"):
        return zero                  # portal guides sampling, no emit
    to_p = _sub(p, spec["position"])
    if _dot(spec["direction"], to_p) <= 0.0:
        if not spec["two_sided"]:
            return zero                  # behind the emitting face
        spec = dict(spec, direction=_scale(spec["direction"], -1.0),
                    corners=None)
    # tangent frame: T toward view azimuth, B = n x T (right-handed)
    cos_v = _dot(n, v)
    t = _sub(v, _scale(n, cos_v))
    tangent = _unit(t, "tangent") if _len(t) > 1e-9 else \
        _unit(_cross((0.0, 0.0, 1.0) if abs(n[2]) < 0.9 else (0.0, 1.0, 0.0), n))
    bitangent = _cross(n, tangent)
    corners = area_corners(spec)
    local = []
    for corner in corners:
        d = _sub(corner, p)
        local.append((_dot(d, tangent), _dot(d, bitangent), _dot(d, n)))
    diffuse = polygon_integral(local) / (2.0 * math.pi)
    a, b, c, d_, amp_a, amp_c = ltc_lookup(roughness, cos_v)
    transformed = [(a * q[0] + b * q[2], c * q[1], d_ * q[0] + q[2])
                   for q in local]
    specular = polygon_integral(transformed) / (2.0 * math.pi)
    radiance = spec["power"] / _light_area(spec) * _modifier_factor(spec, p)
    if spec["range"] > 0:
        dist = _len(to_p)
        radiance *= max(0.0, 1.0 - (dist / spec["range"]) ** 4) ** 2
    return {"diffuse": diffuse, "specular": specular,
            "amp": (amp_a, amp_c), "radiance": radiance, "rgb": spec["rgb"]}


def ltc_shade(point, normal, view_dir, albedo, light, roughness=0.55,
              metallic=0.0, visibility=1.0):
    """Linear RGB radiance from one area light (diffuse + GGX specular).

    ``visibility`` is the shadow factor 0..1 (area_visibility on CPU,
    PCSS in GL). F0 = mix(0.04, albedo, metallic), as in the shader.
    """
    base = _vec(albedo, "albedo")
    comp = ltc_components(point, normal, view_dir, light, roughness)
    vis = min(1.0, max(0.0, float(visibility)))
    if comp["radiance"] <= 0 or vis <= 0:
        return (0.0, 0.0, 0.0)
    amp_a, amp_c = comp["amp"]
    out = []
    for k in range(3):
        f0 = 0.04 + (base[k] - 0.04) * min(1.0, max(0.0, float(metallic)))
        spec = (f0 * amp_a + (1.0 - f0) * amp_c) * comp["specular"]
        out.append(comp["radiance"] * comp["rgb"][k] * vis
                   * (base[k] * comp["diffuse"] + spec))
    return tuple(out)


# ------------------------------------------------------- ground-truth maths
def ggx_brdf_cos(w, v, roughness):
    """GGX BRDF (F=1) * (n.w) for n=+Z; also (1-v.h)^5. Quadrature aid."""
    alpha = max(float(roughness), 0.03) ** 2
    a2 = alpha * alpha
    nl = max(w[2], 0.0)
    if nl <= 0 or v[2] <= 0:
        return 0.0, 1.0
    h = _unit(_add(w, v), "half vector")
    nh = max(h[2], 0.0)
    vh = max(_dot(v, h), 0.0)
    dist = a2 / (math.pi * (nh * nh * (a2 - 1.0) + 1.0) ** 2)
    def g1(x):
        return 2.0 * x / (x + math.sqrt(a2 + (1.0 - a2) * x * x))
    f = dist * g1(v[2]) * g1(nl) / (4.0 * v[2] * max(nl, 1e-9)) * nl
    return f, (1.0 - vh) ** 5


def rect_quadrature(point, normal, view_dir, albedo, light,
                    roughness=0.55, metallic=0.0, grid=160):
    """Brute-force grid integration over the light face (ground truth).

    Same conventions as ltc_shade; used by tests/proof to measure LTC
    error. ``grid`` x ``grid`` samples, pure Python -- proof-sized only.
    """
    spec = _light_spec(light)
    p = _vec(point, "point")
    n = _unit(_vec(normal, "normal"), "normal")
    v = _unit(_vec(view_dir, "view_dir"), "view_dir")
    base = _vec(albedo, "albedo")
    if _dot(spec["direction"], _sub(p, spec["position"])) <= 0:
        if not spec["two_sided"]:
            return (0.0, 0.0, 0.0)
        spec = dict(spec, direction=_scale(spec["direction"], -1.0))
    right, up = area_frame(spec["direction"])
    cos_v = _dot(n, v)
    t = _sub(v, _scale(n, cos_v))
    tangent = _unit(t, "tangent") if _len(t) > 1e-9 else \
        _unit(_cross((0.0, 0.0, 1.0) if abs(n[2]) < 0.9 else (0.0, 1.0, 0.0), n))
    bitangent = _cross(n, tangent)
    radiance = spec["power"] / _light_area(spec)
    if spec["range"] > 0:
        dist = _len(_sub(p, spec["position"]))
        radiance *= max(0.0, 1.0 - (dist / spec["range"]) ** 4) ** 2
    total = [0.0, 0.0, 0.0]
    eff_height = _eff_height(spec)
    cell = spec["width"] * eff_height / (grid * grid)
    for iy in range(grid):
        fy = (iy + 0.5) / grid - 0.5
        for ix in range(grid):
            fx = (ix + 0.5) / grid - 0.5
            if not _inside(spec, fx, fy):
                continue
            q = _add(spec["position"],
                     _add(_scale(right, fx * spec["width"]),
                          _scale(up, fy * eff_height)))
            d = _sub(q, p)
            dist = _len(d)
            w = _scale(d, 1.0 / dist)
            cos_emit = max(0.0, -_dot(spec["direction"], w))
            cos_recv = max(0.0, _dot(n, w))
            if cos_emit <= 0 or cos_recv <= 0:
                continue
            weight = radiance * cos_emit * cell / (dist * dist)
            # GGX in tangent space (n=+Z, v in XZ plane)
            w_t = (_dot(w, tangent), _dot(w, bitangent), _dot(w, n))
            v_t = (_dot(v, tangent), _dot(v, bitangent), _dot(v, n))
            f, fres = ggx_brdf_cos(w_t, v_t, roughness)
            for k in range(3):
                f0 = 0.04 + (base[k] - 0.04) * float(metallic)
                spec_r = f * (f0 + (1.0 - f0) * fres)
                total[k] += weight * spec["rgb"][k] * (
                    base[k] / math.pi * cos_recv + spec_r)
    return tuple(total)


# ------------------------------------------------------------------ shadows
def _ray_sphere(origin, direction, centre, radius, max_t):
    oc = _sub(origin, centre)
    b = _dot(oc, direction)
    c = _dot(oc, oc) - radius * radius
    disc = b * b - c
    if disc < 0:
        return False
    t = -b - math.sqrt(disc)
    return 1e-4 < t < max_t


def _ray_box(origin, direction, lo, hi, max_t):
    t_lo, t_hi = 0.0, max_t
    for k in range(3):
        if abs(direction[k]) < 1e-12:
            if origin[k] < lo[k] or origin[k] > hi[k]:
                return False
            continue
        t1 = (lo[k] - origin[k]) / direction[k]
        t2 = (hi[k] - origin[k]) / direction[k]
        t_lo = max(t_lo, min(t1, t2))
        t_hi = min(t_hi, max(t1, t2))
        if t_lo > t_hi:
            return False
    return t_hi > 1e-4 and t_lo < max_t


def _occluder(spec):
    if isinstance(spec, dict):
        if "sphere" in spec:
            centre, radius = spec["sphere"]
            return ("sphere", _vec(centre, "sphere centre"), float(radius))
        if "box" in spec:
            lo, hi = spec["box"]
            return ("box", _vec(lo, "box lo"), _vec(hi, "box hi"))
    if isinstance(spec, (list, tuple)) and spec:
        if spec[0] == "sphere":
            return ("sphere", _vec(spec[1], "sphere centre"), float(spec[2]))
        if spec[0] == "box":
            return ("box", _vec(spec[1], "box lo"), _vec(spec[2], "box hi"))
    raise ValueError(f"occluder must be {{'sphere': (centre, r)}} or "
                     f"{{'box': (lo, hi)}}, got {spec!r}.")


def area_visibility(point, normal, light, occluders, samples=16):
    """Exact-ish shadow factor 0..1: stratified samples over the light
    face ray-tested against sphere/box occluders. 1 = fully lit,
    0 = umbra, between = penumbra (this is what PCSS approximates)."""
    spec = _light_spec(light)
    p = _vec(point, "point")
    n = _unit(_vec(normal, "normal"), "normal")
    if _dot(spec["direction"], _sub(p, spec["position"])) <= 0 \
            and not spec["two_sided"]:
        return 0.0
    occ = [_occluder(o) for o in occluders]
    if not occ:
        return 1.0
    right, up = area_frame(spec["direction"])
    eff_height = _eff_height(spec)
    origin = _add(p, _scale(n, 1e-3))
    lit = total = 0
    for iy in range(samples):
        fy = (iy + 0.5) / samples - 0.5
        for ix in range(samples):
            fx = (ix + 0.5) / samples - 0.5
            if not _inside(spec, fx, fy):
                continue
            q = _add(spec["position"],
                     _add(_scale(right, fx * spec["width"]),
                          _scale(up, fy * eff_height)))
            d = _sub(q, origin)
            dist = _len(d)
            direction = _scale(d, 1.0 / dist)
            total += 1
            blocked = False
            for kind, a, b in occ:
                hit = _ray_sphere(origin, direction, a, b, dist - 1e-3) \
                    if kind == "sphere" else \
                    _ray_box(origin, direction, a, b, dist - 1e-3)
                if hit:
                    blocked = True
                    break
            if not blocked:
                lit += 1
    return lit / total if total else 1.0


def linear_depth(depth01, near, far):
    """OpenGL perspective depth 0..1 -> view distance. Mirrors GLSL."""
    z = min(1.0, max(0.0, float(depth01)))
    return near * far / max(far - z * (far - near), 1e-9)


def pcss_radius_texels(light_radius, d_blocker, d_receiver, tile_size,
                       tan_half_fov):
    """PCSS penumbra radius in shadow-map texels. Mirrors the GLSL in
    multilight.py: penumbra world width = light diameter *
    (d_receiver - d_blocker) / d_blocker, projected into the tile.
    Zero at contact (d_blocker == d_receiver), grows with light size
    and with occluder-to-receiver distance."""
    if d_blocker <= 0 or d_receiver <= d_blocker:
        return 0.0
    penumbra = 2.0 * light_radius * (d_receiver - d_blocker) / d_blocker
    uv_radius = penumbra / (2.0 * d_receiver * tan_half_fov)
    return uv_radius * tile_size


# ------------------------------------------------------------------ GL side
def ltc_texture_bytes():
    """(mat_bytes, amp_bytes): RGBA float32 16x16, row 0 = roughness min.
    mat texel = (a, b, c, d), amp texel = (A, C, 0, 0)."""
    if not _TABLE:
        raise RuntimeError("LTC table missing; run fit_ltc_table() to rebuild.")
    mat, amp = [], []
    for row in _TABLE:
        for a, b, c, d, amp_a, amp_c in row:
            mat.extend((a, b, c, d))
            amp.extend((amp_a, amp_c, 0.0, 0.0))
    return (struct.pack(f"<{len(mat)}f", *mat),
            struct.pack(f"<{len(amp)}f", *amp))


def create_ltc_textures(ctx):
    """Create the two LTC lookup textures on a moderngl-like ctx.
    Returns (mat, amp) or None when ctx cannot make textures (fakes)."""
    make = getattr(ctx, "texture", None)
    if make is None:
        return None
    mat_bytes, amp_bytes = ltc_texture_bytes()
    textures = []
    for data in (mat_bytes, amp_bytes):
        tex = make((TABLE_SIZE, TABLE_SIZE), 4, data=data, dtype="f4")
        try:
            import moderngl as gl
            tex.filter = (gl.LINEAR, gl.LINEAR)
        except Exception:
            pass
        tex.repeat_x = tex.repeat_y = False
        textures.append(tex)
    return tuple(textures)


def bind_ltc_textures(program, textures):
    """Bind LTC textures on units 12/13 and point the samplers at them.
    Guarded so fake programs/ctx in unit tests exercise install too."""
    if not textures:
        return []
    done = []
    for name, unit, tex in (("ml_ltc_mat", LTC_MAT_UNIT, textures[0]),
                            ("ml_ltc_amp", LTC_AMP_UNIT, textures[1])):
        tex.use(unit)
        try:
            uniform = program[name]
        except Exception:
            continue
        if hasattr(uniform, "value"):
            uniform.value = unit
        else:
            uniform.write(struct.pack("<i", unit))
        done.append(name)
    return done


# ------------------------------------------------------------- table fitting
def fit_ltc_table(size=TABLE_SIZE, samples=72):
    """Refit the GGX LTC table from scratch (numpy + scipy).

    Importance-sampled (GGX D + uniform hemisphere mixture) L3 fit of
    the LTC density to the normalized GGX lobe per (roughness, cos_view)
    grid point, with hemisphere renormalisation folded into A/C.
    Returns (table, stats); the shipped _TABLE came from this code.
    """
    import numpy as np
    from scipy.optimize import least_squares

    roughs = [ROUGH_MIN + (1 - ROUGH_MIN) * (i / (size - 1)) ** 2
              for i in range(size)]
    cosvs = [math.cos(THETA_MAX * i / (size - 1)) for i in range(size)]

    def ggx(W, v, rough):
        alpha = max(rough, 0.03) ** 2; a2 = alpha * alpha
        h = W + v
        h = h / np.maximum(np.linalg.norm(h, axis=1, keepdims=True), 1e-12)
        nh = np.maximum(h[:, 2], 0); nl = np.maximum(W[:, 2], 0)
        vh = np.maximum(np.sum(v * h, axis=1), 0)
        dist = a2 / (np.pi * ((nh * nh) * (a2 - 1) + 1) ** 2)
        def g1(x): return 2 * x / (x + np.sqrt(a2 + (1 - a2) * x * x))
        f = dist * g1(v[2]) * g1(nl) / (4 * v[2] * np.maximum(nl, 1e-6)) * nl
        return np.where(nl > 0, f, 0), (1 - vh) ** 5

    def sample_set(v, rough):
        alpha = max(rough, 0.03) ** 2; a2 = alpha * alpha
        u = (np.arange(samples) + .5) / samples
        U1, U2 = np.meshgrid(u, u); phi = 2 * np.pi * U2
        cos_h = np.sqrt((1 - U1) / (1 + (a2 - 1) * U1))
        sin_h = np.sqrt(1 - cos_h ** 2)
        H = np.stack([sin_h * np.cos(phi), sin_h * np.sin(phi), cos_h],
                     axis=2).reshape(-1, 3)
        Wg = 2 * np.maximum(H @ v, 0)[:, None] * H - v
        Z, PHI = np.meshgrid(u, u * 2 * np.pi); s = np.sqrt(1 - Z * Z)
        Wu = np.stack([s * np.cos(PHI), s * np.sin(PHI), Z],
                      axis=2).reshape(-1, 3)
        W = np.concatenate([Wg, Wu])
        h = W + v
        h = h / np.maximum(np.linalg.norm(h, axis=1, keepdims=True), 1e-12)
        vh = np.maximum(h @ v, 0)
        dist = a2 / (np.pi * ((h[:, 2] ** 2) * (a2 - 1) + 1) ** 2)
        pg = np.where((W[:, 2] > 0) & (vh > 0),
                      dist * np.maximum(h[:, 2], 0) / (4 * np.maximum(vh, 1e-9)),
                      0)
        return W, 0.5 * pg + 0.5 / (2 * np.pi)

    def fit_one(rough, cosv, x0):
        v = np.array([math.sqrt(max(0.0, 1 - cosv * cosv)), 0, cosv])
        W, pdf = sample_set(v, rough)
        f, fp = ggx(W, v, rough)
        amp_a = float(np.mean(f / pdf)); amp_c = float(np.mean(f * fp / pdf))
        target = f / amp_a; wgt = 1.0 / (len(W) * pdf)
        x, y, z = W[:, 0], W[:, 1], W[:, 2]
        def g_of(p):
            a, c = np.exp(p[0]), np.exp(p[2]); b, d = p[1], p[3]
            mx, my, mz = a * x + b * z, c * y, d * x + z
            nn = np.sqrt(mx * mx + my * my + mz * mz)
            return np.maximum(mz / nn, 0) / math.pi * abs(c * (a - b * d)) / nn ** 3
        def resid(p):
            g = g_of(p); k = 1.0 / max(np.sum(g * wgt), 1e-12)
            diff = k * g - target
            return np.sign(diff) * np.abs(diff) ** 1.5 * np.sqrt(wgt)
        a0 = 1.0 / max(max(rough, 0.03) ** 2, 0.02)
        tanv = math.tan(math.acos(min(cosv, 0.999)))
        starts = [x0, np.array([math.log(a0), a0 * tanv, math.log(a0), 0.0]),
                  np.array([x0[0], np.exp(x0[0]) * tanv, x0[2], -0.3])]
        lo = np.array([-2, -2000, -2, -50]) + 1e-9
        hi = np.array([7, 2000, 7, 50]) - 1e-9
        sols = [least_squares(resid, np.clip(st, lo, hi),
                              bounds=([-2, -2000, -2, -50], [7, 2000, 7, 50]),
                              xtol=1e-12, ftol=1e-12, max_nfev=300)
                for st in starts]
        sol = min(sols, key=lambda s_: float(np.sum(s_.fun ** 2)))
        a, c = float(np.exp(sol.x[0])), float(np.exp(sol.x[2]))
        b, d = float(sol.x[1]), float(sol.x[3])
        g = g_of(sol.x); k = 1.0 / float(np.sum(g * wgt))
        rel = float(np.sqrt(np.sum((k * g - target) ** 2 * wgt) /
                            np.sum(target ** 2 * wgt)))
        return (a, b, c, d, amp_a * k, amp_c * k), rel, sol.x

    rows, rels = {}, []
    for ri in range(size - 1, -1, -1):
        rough = roughs[ri]
        a0 = 1.0 / max(max(rough, 0.03) ** 2, 0.02)
        x = np.array([math.log(a0), 0.0, math.log(a0), 0.0])
        row = []
        for ci in range(size):
            entry, rel, x = fit_one(rough, cosvs[ci], x)
            row.append(entry); rels.append(rel)
        rows[ri] = row
    table = tuple(tuple(rows[i]) for i in range(size))
    return table, {"rel_l2_mean": float(np.mean(rels)),
                   "rel_l2_max": float(np.max(rels)), "size": size}



# -------------------------------------- textured / sampled / portal area
def textured_area_shade(point, normal, view_dir, albedo, light, texture,
                        roughness=0.55, metallic=0.0, visibility=1.0):
    """Area light with an emissive texture (Blender light node texture).

    ``texture`` is rows (top..bottom) of scalars or RGB multipliers over
    the face. The face is split into one sub-rect per texel, each shaded
    with exact LTC; total power is preserved (texture normalised by its
    mean), so a uniform texture reproduces ltc_shade. Rect/square only
    (disk/ellipse textures need UV mapping this API does not invent)."""
    spec = _light_spec(light)
    if spec["shape"] not in ("rect", "square"):
        raise ValueError("textured_area_shade needs a rect/square area light.")
    rows = [list(r) for r in texture]
    if not rows or not rows[0] or any(len(r) != len(rows[0]) for r in rows):
        raise ValueError("texture must be a non-empty rectangular grid.")
    cells = []
    for row in rows:
        for texel in row:
            rgb = _vec(texel, "texture texel") if isinstance(texel, (list, tuple)) \
                else (float(texel),) * 3
            if any(c < 0 for c in rgb):
                raise ValueError("texture texels must be >= 0.")
            cells.append(rgb)
    mean = tuple(sum(c[i] for c in cells) / len(cells) for i in range(3))
    if max(mean) <= 0:
        return (0.0, 0.0, 0.0)
    right, up = area_frame(spec["direction"])
    ny, nx = len(rows), len(rows[0])
    total = [0.0, 0.0, 0.0]
    for iy in range(ny):
        for ix in range(nx):
            texel = cells[iy * nx + ix]
            if max(texel) <= 0:
                continue
            fx, fy = (ix + 0.5) / nx - 0.5, 0.5 - (iy + 0.5) / ny
            centre = _add(spec["position"],
                          _add(_scale(right, fx * spec["width"]),
                               _scale(up, fy * spec["height"])))
            sub = dict(spec, position=centre, corners=None,
                       width=spec["width"] / nx, height=spec["height"] / ny,
                       shape="rect",
                       power=spec["power"] / (nx * ny),
                       rgb=tuple(spec["rgb"][i] * texel[i] / max(mean[i], 1e-12)
                                 for i in range(3)))
            rgb = ltc_shade(point, normal, view_dir, albedo, sub,
                            roughness, metallic, visibility)
            for i in range(3):
                total[i] += rgb[i]
    return tuple(total)


def sample_area_light(light, u, v):
    """Uniform point on the emitter for (u,v) in 0..1 (MIS/portal
    sampling) -> (point, normal, pdf_area). Disk/ellipse use the
    concentric-ish sqrt mapping; pdf = 1/area."""
    spec = _light_spec(light)
    u, v = float(u), float(v)
    if not (0 <= u <= 1 and 0 <= v <= 1):
        raise ValueError(f"sample u/v must be 0..1, got {(u, v)!r}.")
    right, up = area_frame(spec["direction"])
    if spec["shape"] in ("disk", "ellipse"):
        r, th = math.sqrt(u), 2 * math.pi * v
        fx, fy = 0.5 * r * math.cos(th), 0.5 * r * math.sin(th)
    else:
        fx, fy = u - 0.5, v - 0.5
    point = _add(spec["position"],
                 _add(_scale(right, fx * spec["width"]),
                      _scale(up, fy * _eff_height(spec))))
    return point, spec["direction"], 1.0 / _light_area(spec)


def portal_sampling_weight(light, point, normal):
    """Relative MIS weight for guiding environment samples through a
    portal area light: solid-angle-ish term area*cos(emit)*cos(recv)/d^2
    (0 for non-portals / back-facing). Bigger = sample it more."""
    spec = _light_spec(light)
    if not spec.get("is_portal"):
        return 0.0
    p = _vec(point, "point")
    to_light = _sub(spec["position"], p)
    d = _len(to_light)
    if d < 1e-9:
        return 0.0
    cos_emit = max(0.0, _dot(spec["direction"], _scale(_sub(p, spec["position"]), 1.0 / d)))
    cos_recv = max(0.0, _dot(_unit(_vec(normal, "normal"), "normal"),
                             _scale(to_light, 1.0 / d)))
    return _light_area(spec) * cos_emit * cos_recv / (d * d)


def cheat_sheet():
    return ("area_ltc: rect/disk area lights via LTC (Heitz 2016) -- "
            "ltc_shade(point, normal, view, albedo, light, roughness, "
            "metallic, visibility); area_corners(light); "
            "area_visibility(point, normal, light, occluders) exact "
            "sampled shadow factor; GL: install_multilight(renderer, "
            "rig, shadows=True) now shades area lights with LTC and "
            "casts PCSS soft shadows (1 atlas tile per area light, "
            "penumbra grows with light size). power = total power, "
            "L = power/area, far-field exposure unchanged.")
