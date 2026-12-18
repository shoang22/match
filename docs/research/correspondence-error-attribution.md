# Where per-frame MATCH's correspondence error on Multiface comes from (#99)

Per-frame MATCH misses the registered mesh by 3.5-4.4 mm on face skin, while its frame-to-frame jitter is about 0.5 mm. This note asks whether that error comes from the TEMPEH coarse mesh or from MATCH's offset, and how the answer changes by region.

**Short answer.** On face skin the error is TEMPEH's, and it is sliding. About 90% of it lies along the surface, and that tangential part comes through MATCH's offset unchanged: 3.92 → 3.92, 3.01 → 3.25, 4.09 → 4.07 and 3.93 → 4.08 mm on the four takes. The offset only fixes depth: the normal part drops from 1.2-2.5 mm to 0.9-1.3 mm. The error is also a fixed bias: the bias alone is 4.27 of 4.33 mm on 8870559. Eyelids are the one region where the offset reliably helps. In the mouth interior it hurts or does nothing.

## Method

Code: `scripts/match/attribute_correspondence_error.py`. Configs: `configs/match/attribute_correspondence_error_multiface_*.gin`, about 3 min per take on the 4090. No rendering, no training.

- Pretrained per-frame MATCH (uv_res_1024, 860k), every frame of the four takes from the canonical-appearance probe (#95): 8870559 and 5372021 `SEN_a_good_morrow_to_you_my_boy`, 002645310 `SEN_a_good_morrow_to_you_my_boy` (150-camera rig, long hair) and 002914589 `SEN_boy_youre_stirrin_early_a_sleepy_voice_said`. Same inputs as the sequence evaluation, which also loads each take's held-out cameras. They play no part in this geometry-only measurement.
- Each texel's final position is its TEMPEH part (the coarse-mesh point at the texel, `forward_gaussians(return_tempeh_xyz=True)`) plus MATCH's offset. `metrics.CorrespondenceError` scores both against the registered-mesh position of the texel's spot. A new `position_key` picks which one it scores.
- The error vector is taken in the frame of the texel's registered-mesh triangle. Its part along the surface is tangential (the texel sits on the wrong spot, i.e. sliding). Its part along the normal is depth. The split was cheap: the collector already built those frames for motion error. It now also splits the per-frame error and the bias.
- Regions: the probe's (mouth interior, eye openings, eyelids, other skin), the whole face skin as the sequence evaluation scores it (`skin`, fitting_region_skin, which includes eyelids and lips), and the template's ears, neck and scalp vertex groups.
- "Texels closer" is the share of a region's texels whose distance, averaged over frames, is smaller for the final position than for the TEMPEH part.
- Checks against earlier runs: final skin error is 4.33 / 3.53 / 4.39 / 4.29 mm, matching #84's 3.53-4.39. Skin jitter on 8870559 is 0.36 mm for the TEMPEH part and 0.56 mm final, matching #74's 0.36 / 0.57.

## Correspondence error, mm (mean over texels and frames)

| region | take | TEMPEH (tang / normal) | final (tang / normal) | final - TEMPEH | texels closer |
|---|---|---|---|---|---|
| mouth_interior | 8870559 | 3.61 (3.13 / 1.50) | 3.62 (2.77 / 2.00) | +0.01 | 55% |
| mouth_interior | 5372021 | 2.01 (1.87 / 0.57) | 2.51 (1.78 / 1.50) | +0.50 | 23% |
| mouth_interior | 002645310 | 2.96 (2.51 / 1.32) | 3.28 (2.82 / 1.37) | +0.31 | 50% |
| mouth_interior | 002914589 | 2.65 (2.26 / 1.24) | 2.73 (2.18 / 1.35) | +0.07 | 57% |
| eye_openings | 8870559 | 2.20 (1.65 / 1.25) | 2.61 (2.01 / 1.45) | +0.42 | 35% |
| eye_openings | 5372021 | 2.38 (2.09 / 0.96) | 2.66 (2.21 / 1.20) | +0.28 | 40% |
| eye_openings | 002645310 | 3.80 (3.52 / 1.21) | 3.46 (3.03 / 1.38) | -0.34 | 65% |
| eye_openings | 002914589 | 2.83 (2.59 / 0.93) | 2.72 (2.13 / 1.40) | -0.11 | 59% |
| eyelids | 8870559 | 3.14 (2.40 / 1.71) | 2.77 (2.35 / 1.12) | -0.37 | 66% |
| eyelids | 5372021 | 2.65 (2.09 / 1.31) | 2.34 (2.01 / 0.89) | -0.31 | 65% |
| eyelids | 002645310 | 3.81 (3.38 / 1.34) | 3.15 (2.83 / 1.05) | -0.66 | 76% |
| eyelids | 002914589 | 2.99 (2.76 / 0.87) | 2.63 (2.36 / 0.88) | -0.36 | 68% |
| other_skin | 8870559 | 5.12 (4.01 / 2.52) | 4.41 (4.01 / 1.32) | -0.71 | 64% |
| other_skin | 5372021 | 3.57 (3.06 / 1.47) | 3.60 (3.32 / 1.06) | +0.03 | 51% |
| other_skin | 002645310 | 4.65 (4.13 / 1.61) | 4.46 (4.14 / 1.16) | -0.19 | 60% |
| other_skin | 002914589 | 4.29 (3.99 / 1.17) | 4.38 (4.18 / 0.93) | +0.08 | 49% |
| skin | 8870559 | 5.02 (3.92 / 2.48) | 4.33 (3.92 / 1.31) | -0.69 | 64% |
| skin | 5372021 | 3.52 (3.01 / 1.46) | 3.53 (3.25 / 1.05) | +0.01 | 52% |
| skin | 002645310 | 4.60 (4.09 / 1.59) | 4.39 (4.07 / 1.15) | -0.21 | 61% |
| skin | 002914589 | 4.23 (3.93 / 1.15) | 4.29 (4.08 / 0.92) | +0.06 | 50% |
| ears | 8870559 | 7.35 (5.41 / 4.30) | 5.44 (4.16 / 2.87) | -1.92 | 69% |
| ears | 5372021 | 5.32 (4.17 / 2.59) | 5.33 (4.43 / 2.31) | +0.01 | 48% |
| ears | 002645310 | 5.63 (4.55 / 2.54) | 6.05 (5.09 / 2.55) | +0.42 | 43% |
| ears | 002914589 | 5.00 (3.76 / 2.72) | 5.15 (3.90 / 2.68) | +0.15 | 45% |
| neck | 8870559 | 10.50 (7.99 / 5.83) | 10.35 (8.39 / 4.76) | -0.15 | 57% |
| neck | 5372021 | 7.13 (6.11 / 2.92) | 10.28 (8.51 / 4.71) | +3.15 | 28% |
| neck | 002645310 | 20.24 (16.49 / 9.70) | 19.29 (15.75 / 8.96) | -0.95 | 61% |
| neck | 002914589 | 10.98 (9.40 / 4.54) | 10.52 (9.54 / 3.56) | -0.46 | 57% |
| scalp | 8870559 | 12.18 (9.55 / 6.20) | 14.10 (11.07 / 7.26) | +1.92 | 31% |
| scalp | 5372021 | 11.20 (6.14 / 8.18) | 14.93 (9.42 / 10.00) | +3.73 | 18% |
| scalp | 002645310 | 28.02 (22.64 / 12.91) | 23.31 (19.15 / 9.80) | -4.71 | 82% |
| scalp | 002914589 | 22.12 (14.94 / 14.33) | 21.95 (15.11 / 14.25) | -0.17 | 42% |

Bias is the mean over texels of |error averaged over frames|. On skin, bias and the per-frame error are nearly the same: final 4.27 vs 4.33 mm (8870559), 3.50 vs 3.53, 4.30 vs 4.39, 4.25 vs 4.29. What moves frame to frame (RMS about each texel's mean) is 0.46-0.92 mm. Per-take tables with the bias split: `correspondence-error-attribution/table_*.md`.

## Jitter and motion error by source, mm

Jitter is |x[t+1] - 2x[t] + x[t-1]| averaged over texels and frames. Motion error is the frame-to-frame change of the error vector, median over pairs of the median over texels.

| region | take | jitter TEMPEH / offset / final | motion error TEMPEH tang / normal | final tang / normal |
|---|---|---|---|---|
| mouth_interior | 8870559 | 0.43 / 1.20 / 1.29 | 0.21 / 0.11 | 0.40 / 0.26 |
| mouth_interior | 5372021 | 0.38 / 0.84 / 0.92 | 0.11 / 0.07 | 0.23 / 0.15 |
| mouth_interior | 002645310 | 0.53 / 1.27 / 1.32 | 0.19 / 0.08 | 0.43 / 0.28 |
| mouth_interior | 002914589 | 0.40 / 1.09 / 1.16 | 0.16 / 0.08 | 0.37 / 0.27 |
| eye_openings | 8870559 | 0.33 / 0.53 / 0.59 | 0.10 / 0.08 | 0.17 / 0.12 |
| eye_openings | 5372021 | 0.14 / 0.30 / 0.30 | 0.05 / 0.04 | 0.10 / 0.08 |
| eye_openings | 002645310 | 0.35 / 0.65 / 0.63 | 0.09 / 0.08 | 0.17 / 0.14 |
| eye_openings | 002914589 | 0.30 / 0.51 / 0.55 | 0.10 / 0.09 | 0.18 / 0.13 |
| eyelids | 8870559 | 0.29 / 0.46 / 0.51 | 0.10 / 0.07 | 0.17 / 0.11 |
| eyelids | 5372021 | 0.14 / 0.28 / 0.29 | 0.05 / 0.03 | 0.11 / 0.07 |
| eyelids | 002645310 | 0.33 / 0.48 / 0.49 | 0.10 / 0.08 | 0.17 / 0.11 |
| eyelids | 002914589 | 0.30 / 0.43 / 0.47 | 0.11 / 0.08 | 0.16 / 0.12 |
| other_skin | 8870559 | 0.36 / 0.49 / 0.56 | 0.13 / 0.08 | 0.22 / 0.12 |
| other_skin | 5372021 | 0.28 / 0.35 / 0.42 | 0.10 / 0.05 | 0.15 / 0.08 |
| other_skin | 002645310 | 0.46 / 0.58 / 0.64 | 0.15 / 0.09 | 0.22 / 0.12 |
| other_skin | 002914589 | 0.38 / 0.48 / 0.55 | 0.15 / 0.08 | 0.23 / 0.12 |
| skin | 8870559 | 0.36 / 0.49 / 0.55 | 0.13 / 0.08 | 0.22 / 0.12 |
| skin | 5372021 | 0.28 / 0.34 / 0.41 | 0.09 / 0.05 | 0.15 / 0.08 |
| skin | 002645310 | 0.45 / 0.57 / 0.63 | 0.14 / 0.08 | 0.22 / 0.12 |
| skin | 002914589 | 0.37 / 0.48 / 0.55 | 0.15 / 0.08 | 0.22 / 0.12 |
| ears | 8870559 | 0.41 / 0.75 / 0.80 | 0.16 / 0.09 | 0.27 / 0.15 |
| ears | 5372021 | 0.30 / 0.55 / 0.59 | 0.12 / 0.06 | 0.21 / 0.11 |
| ears | 002645310 | 0.54 / 1.85 / 1.83 | 0.17 / 0.11 | 0.41 / 0.26 |
| ears | 002914589 | 0.40 / 0.84 / 0.89 | 0.18 / 0.10 | 0.31 / 0.18 |
| neck | 8870559 | 0.80 / 1.91 / 1.94 | 0.38 / 0.21 | 0.59 / 0.32 |
| neck | 5372021 | 0.72 / 1.38 / 1.48 | 0.30 / 0.16 | 0.44 / 0.24 |
| neck | 002645310 | 1.63 / 3.75 / 3.80 | 0.51 / 0.31 | 0.82 / 0.44 |
| neck | 002914589 | 0.83 / 1.71 / 1.71 | 0.32 / 0.19 | 0.50 / 0.27 |
| scalp | 8870559 | 0.65 / 1.44 / 1.51 | 0.24 / 0.13 | 0.52 / 0.26 |
| scalp | 5372021 | 0.78 / 1.35 / 1.46 | 0.26 / 0.18 | 0.48 / 0.27 |
| scalp | 002645310 | 1.28 / 3.68 / 3.70 | 0.39 / 0.17 | 0.93 / 0.53 |
| scalp | 002914589 | 1.24 / 2.38 / 2.44 | 0.44 / 0.24 | 0.76 / 0.41 |

## Reading

**Face skin: the error is TEMPEH's, and it is sliding.** On every take the final tangential error is within 0.25 mm of the TEMPEH part's, and on two takes it is slightly worse. The offset cuts the normal part by 0.2-1.2 mm (2.48 → 1.31 on 8870559), so MATCH corrects depth against the images but not position along the surface. Only half to two thirds of skin texels end up closer than the TEMPEH part (49-64%). Overall skin error drops by 0.7 mm on 8870559, 0.2 mm on 002645310 and nothing on the other two takes. The error is nearly all bias: a fixed tangential offset that follows the face. Smoothing over time and temporal losses cannot remove it, because there is no frame-to-frame noise to average away.

**MATCH adds the noise.** The offset accounts for most of the jitter (skin: 0.34-0.57 mm vs 0.28-0.46 for the TEMPEH part) and about doubles skin motion error (tangential 0.09-0.15 → 0.15-0.23 mm). This is the part that output smoothing already removes (#84).

**Eyelids: the offset helps on every take.** Error drops 0.31-0.66 mm, and 65-76% of texels end up closer. On 002645310 and 002914589 that includes sliding (tangential 3.38 → 2.83 and 2.76 → 2.36). The images move the eyelid where TEMPEH's coarse eyelid is wrong.

**Eye openings: mixed** (+0.42, +0.28, -0.34, -0.11 mm).

**Mouth interior: the offset adds error or does nothing** (+0.01 to +0.50 mm, mostly normal). On 5372021 only 23% of texels end up closer. The mouth interior is planar faces across the opening, in both MATCH's template and the registered mesh, so "the spot" there is the plane rather than teeth or tongue. MATCH's offset moves those texels toward whatever the images show between the lips, which takes them off the plane. Reading this as MATCH error says more about the metric than about MATCH.

**Ears: mostly TEMPEH's.** The offset cuts 1.9 mm on 8870559 and leaves the other three takes within 0.4 mm.

**Neck and scalp: no conclusion.** The errors are 7-28 mm against a registered mesh that does not track hair or clothing. The offset adds 3 mm on 5372021 and removes 4.7 mm of scalp error on long-haired 002645310, probably by moving texels onto the hair. These regions should stay out of the correspondence headline, as #97 already keeps it to skin.

## Caveats

- The registered meshes are treated as truth. Their tangential accuracy is unknown (map fog under training losses). A 3-4 mm tangential bias that holds steady over a take is what a TEMPEH bias looks like. It is also what a registration that parameterises the surface differently from TEMPEH looks like. This measurement cannot tell the two apart. If part of it is registration error, MATCH looks worse than it is, but the split still holds: MATCH's offset does not change tangential position on skin.
- One model, four takes, all out of domain (trained on Ava-256 only). A model fine-tuned on Multiface with `p2p_loss` against these meshes would learn to cancel part of the tangential bias, and the headline correspondence error would then be scored against the meshes it trained on (map fog).
- TEMPEH's per-vertex error from #81 (3.5-4.7 mm, held-out subjects, whole mesh) is a different average over different texels and does not replace the numbers above.

## What it means for "Decide temporal context for per-frame geometry"

Jitter is cheap to remove (#84). Correspondence error is a fixed tangential bias inherited from TEMPEH, so temporal context that only smooths (token windows, smoothness losses, recurrent memory) cannot reduce it. Two kinds of fix could. One changes what TEMPEH gives MATCH: fix or condition the coarse mesh, or let the offset move along the surface. The other anchors each texel to a persistent appearance: the shared canonical texture of the chosen representation (#96), or the correlation-based mechanisms from #98 (CoTracker windows, RAFT refinement against the canonical texture). Only those can find the true skin point. Whether that point is the registered mesh's depends on the caveat above.
