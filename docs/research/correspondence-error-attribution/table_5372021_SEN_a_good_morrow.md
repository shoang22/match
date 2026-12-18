# Correspondence-error attribution: 5372021 ['SEN_a_good_morrow_to_you_my_boy']

138 frames. Correspondence error (mm) against the registered mesh, mean over the region's texels and the frames; tangential and normal are the mean |error| along the surface and the normal of the texel's registered-mesh triangle. Bias is the mean over texels of |mean over frames of the error|.

| region | texels | TEMPEH | final | final - TEMPEH | texels closer | TEMPEH tang / normal | final tang / normal | TEMPEH bias tang / normal | final bias tang / normal |
|---|---|---|---|---|---|---|---|---|---|
| mouth_interior | 10836 | 2.01 | 2.51 | +0.50 | 23% | 1.87 / 0.57 | 1.78 / 1.50 | 1.77 / 0.43 | 1.60 / 1.33 |
| eye_openings | 7867 | 2.38 | 2.66 | +0.28 | 40% | 2.09 / 0.96 | 2.21 / 1.20 | 2.08 / 0.95 | 2.19 / 1.19 |
| eyelids | 21803 | 2.65 | 2.34 | -0.31 | 65% | 2.09 / 1.31 | 2.01 / 0.89 | 2.08 / 1.30 | 2.00 / 0.88 |
| other_skin | 359529 | 3.57 | 3.60 | +0.03 | 51% | 3.06 / 1.47 | 3.32 / 1.06 | 3.04 / 1.43 | 3.29 / 1.04 |
| skin | 379891 | 3.52 | 3.53 | +0.01 | 52% | 3.01 / 1.46 | 3.25 / 1.05 | 2.99 / 1.42 | 3.23 / 1.04 |
| ears | 35989 | 5.32 | 5.33 | +0.01 | 48% | 4.17 / 2.59 | 4.43 / 2.31 | 4.16 / 2.59 | 4.41 / 2.30 |
| neck | 258972 | 7.13 | 10.28 | +3.15 | 28% | 6.11 / 2.92 | 8.51 / 4.71 | 6.08 / 2.88 | 8.45 / 4.67 |
| scalp | 290185 | 11.20 | 14.93 | +3.73 | 18% | 6.14 / 8.18 | 9.42 / 10.00 | 6.10 / 8.18 | 9.38 / 9.99 |

Geometric jitter (mm, mean over frames of the mean over texels of |x[t+1] - 2x[t] + x[t-1]|):

| region | TEMPEH part | offset | final |
|---|---|---|---|
| mouth_interior | 0.380 | 0.836 | 0.921 |
| eye_openings | 0.142 | 0.297 | 0.303 |
| eyelids | 0.142 | 0.281 | 0.287 |
| other_skin | 0.283 | 0.346 | 0.417 |
| skin | 0.276 | 0.343 | 0.410 |
| ears | 0.296 | 0.550 | 0.591 |
| neck | 0.718 | 1.385 | 1.475 |
| scalp | 0.784 | 1.351 | 1.457 |

Motion error (mm, median over pairs of the median over texels of the per-frame change of the error vector, tangential / normal), consecutive frames:

| region | TEMPEH tang / normal | final tang / normal |
|---|---|---|
| mouth_interior | 0.11 / 0.07 | 0.23 / 0.15 |
| eye_openings | 0.05 / 0.04 | 0.10 / 0.08 |
| eyelids | 0.05 / 0.03 | 0.11 / 0.07 |
| other_skin | 0.10 / 0.05 | 0.15 / 0.08 |
| skin | 0.09 / 0.05 | 0.15 / 0.08 |
| ears | 0.12 / 0.06 | 0.21 / 0.11 |
| neck | 0.30 / 0.16 | 0.44 / 0.24 |
| scalp | 0.26 / 0.18 | 0.48 / 0.27 |
