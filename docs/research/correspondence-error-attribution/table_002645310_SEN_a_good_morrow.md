# Correspondence-error attribution: 002645310 ['SEN_a_good_morrow_to_you_my_boy']

98 frames. Correspondence error (mm) against the registered mesh, mean over the region's texels and the frames; tangential and normal are the mean |error| along the surface and the normal of the texel's registered-mesh triangle. Bias is the mean over texels of |mean over frames of the error|.

| region | texels | TEMPEH | final | final - TEMPEH | texels closer | TEMPEH tang / normal | final tang / normal | TEMPEH bias tang / normal | final bias tang / normal |
|---|---|---|---|---|---|---|---|---|---|
| mouth_interior | 10836 | 2.96 | 3.28 | +0.31 | 50% | 2.51 / 1.32 | 2.82 / 1.37 | 2.37 / 1.27 | 2.69 / 1.13 |
| eye_openings | 7867 | 3.80 | 3.46 | -0.34 | 65% | 3.52 / 1.21 | 3.03 / 1.38 | 3.48 / 1.12 | 2.98 / 1.32 |
| eyelids | 21803 | 3.81 | 3.15 | -0.66 | 76% | 3.38 / 1.34 | 2.83 / 1.05 | 3.35 / 1.28 | 2.80 / 1.01 |
| other_skin | 359529 | 4.65 | 4.46 | -0.19 | 60% | 4.13 / 1.61 | 4.14 / 1.16 | 4.05 / 1.52 | 4.06 / 1.12 |
| skin | 379891 | 4.60 | 4.39 | -0.21 | 61% | 4.09 / 1.59 | 4.07 / 1.15 | 4.01 / 1.50 | 4.00 / 1.11 |
| ears | 35989 | 5.63 | 6.05 | +0.42 | 43% | 4.55 / 2.54 | 5.09 / 2.55 | 4.50 / 2.48 | 4.96 / 2.45 |
| neck | 258972 | 20.24 | 19.29 | -0.95 | 61% | 16.49 / 9.70 | 15.75 / 8.96 | 16.25 / 9.40 | 15.57 / 8.81 |
| scalp | 290185 | 28.02 | 23.31 | -4.71 | 82% | 22.64 / 12.91 | 19.15 / 9.80 | 22.55 / 12.87 | 19.00 / 9.65 |

Geometric jitter (mm, mean over frames of the mean over texels of |x[t+1] - 2x[t] + x[t-1]|):

| region | TEMPEH part | offset | final |
|---|---|---|---|
| mouth_interior | 0.528 | 1.269 | 1.323 |
| eye_openings | 0.348 | 0.652 | 0.633 |
| eyelids | 0.331 | 0.482 | 0.487 |
| other_skin | 0.458 | 0.576 | 0.638 |
| skin | 0.451 | 0.571 | 0.630 |
| ears | 0.541 | 1.846 | 1.832 |
| neck | 1.629 | 3.748 | 3.798 |
| scalp | 1.275 | 3.681 | 3.702 |

Motion error (mm, median over pairs of the median over texels of the per-frame change of the error vector, tangential / normal), consecutive frames:

| region | TEMPEH tang / normal | final tang / normal |
|---|---|---|
| mouth_interior | 0.19 / 0.08 | 0.43 / 0.28 |
| eye_openings | 0.09 / 0.08 | 0.17 / 0.14 |
| eyelids | 0.10 / 0.08 | 0.17 / 0.11 |
| other_skin | 0.15 / 0.09 | 0.22 / 0.12 |
| skin | 0.14 / 0.08 | 0.22 / 0.12 |
| ears | 0.17 / 0.11 | 0.41 / 0.26 |
| neck | 0.51 / 0.31 | 0.82 / 0.44 |
| scalp | 0.39 / 0.17 | 0.93 / 0.53 |
