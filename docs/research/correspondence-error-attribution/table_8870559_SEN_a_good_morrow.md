# Correspondence-error attribution: 8870559 ['SEN_a_good_morrow_to_you_my_boy']

123 frames. Correspondence error (mm) against the registered mesh, mean over the region's texels and the frames; tangential and normal are the mean |error| along the surface and the normal of the texel's registered-mesh triangle. Bias is the mean over texels of |mean over frames of the error|.

| region | texels | TEMPEH | final | final - TEMPEH | texels closer | TEMPEH tang / normal | final tang / normal | TEMPEH bias tang / normal | final bias tang / normal |
|---|---|---|---|---|---|---|---|---|---|
| mouth_interior | 10836 | 3.61 | 3.62 | +0.01 | 55% | 3.13 / 1.50 | 2.77 / 2.00 | 2.93 / 1.48 | 2.53 / 1.43 |
| eye_openings | 7867 | 2.20 | 2.61 | +0.42 | 35% | 1.65 / 1.25 | 2.01 / 1.45 | 1.59 / 1.23 | 1.94 / 1.39 |
| eyelids | 21803 | 3.14 | 2.77 | -0.37 | 66% | 2.40 / 1.71 | 2.35 / 1.12 | 2.35 / 1.68 | 2.30 / 1.09 |
| other_skin | 359529 | 5.12 | 4.41 | -0.71 | 64% | 4.01 / 2.52 | 4.01 / 1.32 | 3.97 / 2.49 | 3.96 / 1.29 |
| skin | 379891 | 5.02 | 4.33 | -0.69 | 64% | 3.92 / 2.48 | 3.92 / 1.31 | 3.88 / 2.45 | 3.87 / 1.28 |
| ears | 35989 | 7.35 | 5.44 | -1.92 | 69% | 5.41 / 4.30 | 4.16 / 2.87 | 5.39 / 4.28 | 4.13 / 2.85 |
| neck | 258972 | 10.50 | 10.35 | -0.15 | 57% | 7.99 / 5.83 | 8.39 / 4.76 | 7.89 / 5.81 | 8.20 / 4.69 |
| scalp | 290185 | 12.18 | 14.10 | +1.92 | 31% | 9.55 / 6.20 | 11.07 / 7.26 | 9.51 / 6.18 | 11.01 / 7.22 |

Geometric jitter (mm, mean over frames of the mean over texels of |x[t+1] - 2x[t] + x[t-1]|):

| region | TEMPEH part | offset | final |
|---|---|---|---|
| mouth_interior | 0.433 | 1.199 | 1.290 |
| eye_openings | 0.334 | 0.531 | 0.593 |
| eyelids | 0.294 | 0.463 | 0.506 |
| other_skin | 0.364 | 0.493 | 0.557 |
| skin | 0.360 | 0.492 | 0.555 |
| ears | 0.408 | 0.751 | 0.798 |
| neck | 0.804 | 1.907 | 1.936 |
| scalp | 0.650 | 1.437 | 1.514 |

Motion error (mm, median over pairs of the median over texels of the per-frame change of the error vector, tangential / normal), consecutive frames:

| region | TEMPEH tang / normal | final tang / normal |
|---|---|---|
| mouth_interior | 0.21 / 0.11 | 0.40 / 0.26 |
| eye_openings | 0.10 / 0.08 | 0.17 / 0.12 |
| eyelids | 0.10 / 0.07 | 0.17 / 0.11 |
| other_skin | 0.13 / 0.08 | 0.22 / 0.12 |
| skin | 0.13 / 0.08 | 0.22 / 0.12 |
| ears | 0.16 / 0.09 | 0.27 / 0.15 |
| neck | 0.38 / 0.21 | 0.59 / 0.32 |
| scalp | 0.24 / 0.13 | 0.52 / 0.26 |
