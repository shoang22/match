# Correspondence-error attribution: 002914589 ['SEN_boy_youre_stirrin_early_a_sleepy_voice_said']

136 frames. Correspondence error (mm) against the registered mesh, mean over the region's texels and the frames; tangential and normal are the mean |error| along the surface and the normal of the texel's registered-mesh triangle. Bias is the mean over texels of |mean over frames of the error|.

| region | texels | TEMPEH | final | final - TEMPEH | texels closer | TEMPEH tang / normal | final tang / normal | TEMPEH bias tang / normal | final bias tang / normal |
|---|---|---|---|---|---|---|---|---|---|
| mouth_interior | 10836 | 2.65 | 2.73 | +0.07 | 57% | 2.26 / 1.24 | 2.18 / 1.35 | 2.22 / 1.22 | 2.10 / 1.21 |
| eye_openings | 7867 | 2.83 | 2.72 | -0.11 | 59% | 2.59 / 0.93 | 2.13 / 1.40 | 2.56 / 0.90 | 2.06 / 1.34 |
| eyelids | 21803 | 2.99 | 2.63 | -0.36 | 68% | 2.76 / 0.87 | 2.36 / 0.88 | 2.73 / 0.80 | 2.32 / 0.83 |
| other_skin | 359529 | 4.29 | 4.38 | +0.08 | 49% | 3.99 / 1.17 | 4.18 / 0.93 | 3.97 / 1.13 | 4.15 / 0.90 |
| skin | 379891 | 4.23 | 4.29 | +0.06 | 50% | 3.93 / 1.15 | 4.08 / 0.92 | 3.91 / 1.11 | 4.05 / 0.90 |
| ears | 35989 | 5.00 | 5.15 | +0.15 | 45% | 3.76 / 2.72 | 3.90 / 2.68 | 3.74 / 2.71 | 3.87 / 2.66 |
| neck | 258972 | 10.98 | 10.52 | -0.46 | 57% | 9.40 / 4.54 | 9.54 / 3.56 | 9.37 / 4.52 | 9.48 / 3.51 |
| scalp | 290185 | 22.12 | 21.95 | -0.17 | 42% | 14.94 / 14.33 | 15.11 / 14.25 | 14.91 / 14.32 | 15.03 / 14.22 |

Geometric jitter (mm, mean over frames of the mean over texels of |x[t+1] - 2x[t] + x[t-1]|):

| region | TEMPEH part | offset | final |
|---|---|---|---|
| mouth_interior | 0.399 | 1.093 | 1.163 |
| eye_openings | 0.303 | 0.512 | 0.550 |
| eyelids | 0.300 | 0.426 | 0.470 |
| other_skin | 0.377 | 0.479 | 0.554 |
| skin | 0.373 | 0.476 | 0.549 |
| ears | 0.403 | 0.840 | 0.893 |
| neck | 0.826 | 1.712 | 1.713 |
| scalp | 1.237 | 2.382 | 2.445 |

Motion error (mm, median over pairs of the median over texels of the per-frame change of the error vector, tangential / normal), consecutive frames:

| region | TEMPEH tang / normal | final tang / normal |
|---|---|---|
| mouth_interior | 0.16 / 0.08 | 0.37 / 0.27 |
| eye_openings | 0.10 / 0.09 | 0.18 / 0.13 |
| eyelids | 0.11 / 0.08 | 0.16 / 0.12 |
| other_skin | 0.15 / 0.08 | 0.23 / 0.12 |
| skin | 0.15 / 0.08 | 0.22 / 0.12 |
| ears | 0.18 / 0.10 | 0.31 / 0.18 |
| neck | 0.32 / 0.19 | 0.50 / 0.27 |
| scalp | 0.44 / 0.24 | 0.76 / 0.41 |
