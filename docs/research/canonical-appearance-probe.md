# Canonical-appearance probe (#95)

How much replay quality does per-frame MATCH lose when a Gaussian attribute is made time-independent over a take?

## Setup

- Model: pretrained per-frame MATCH (uv_res_1024, 860k), trained on Ava-256 only. No training was done for this probe.
- Take: Multiface 8870559 `SEN_a_good_morrow_to_you_my_boy`, all 123 frames at 30 fps. The usual 12 inputs, except the last 3 frames, which see 10 (#89).
- Held-out cameras: 400016, 400028 and 400042, scored on every frame (369 views).
- Variants: colour, opacity or scale replaced by each texel's arithmetic mean over all 123 frames (of the activated value), then all three at once. Position and rotation stay per frame.
- Regions: a pixel belongs to a region when at least 0.5 of its blending weight in the *per-frame* render falls on that region's texels, and the per-frame render covers it (alpha >= 0.5). Every variant is scored on the same pixels.
  - mouth interior: vertex group `mouth`, the faces spanning the mouth opening
  - eye openings: vertex group `eyes`
  - eyelids: `left_eye_region` and `right_eye_region` from `vertex_masks2_ava.npz`, minus the eye openings. This is skin within about 11 mm of the opening.
  - other skin: `fitting_region_skin` minus the eyelids, lips included
  - overall: the foreground mask, as in the sequence evaluation's headline scores
  - covered: the foreground the render covers
- Metrics:
  - Masked PSNR. SSIM and LPIPS (VGG and Alex) are computed as maps over the whole foreground, then averaged over the region.
  - Each variant is scored twice: against the real image, and against the per-frame render. The second isolates the freeze from per-frame MATCH's own error.
  - JOD: FovVideoVDP 1.2.2, `standard_4k`, not foveated, 30 fps, both videos composited onto white with the mask.

The take mean includes every frame being scored, so it is the best case for a canonical texture pooled over the take.

## Results (change from per-frame MATCH, against the real images)

PSNR dB / LPIPS Alex per region, and JOD. The first row is per-frame MATCH's own score; the rest are changes from it.

| frozen | mouth interior | eye openings | eyelids | other skin | covered | JOD |
|---|---|---|---|---|---|---|
| none (per-frame MATCH) | 26.21 / 0.106 | 22.11 / 0.121 | 26.27 / 0.114 | 27.83 / 0.149 | 23.32 / 0.210 | 6.07 |
| colour | **-4.57** / +0.093 | **-1.78** / +0.021 | -0.64 / +0.023 | -0.14 / +0.017 | -0.14 / +0.015 | -0.05 |
| opacity | -0.55 / +0.018 | +0.05 / +0.002 | +0.02 / +0.003 | -0.01 / +0.001 | -0.40 / +0.002 | -0.02 |
| scale | +0.25 / +0.006 | +0.02 / -0.000 | +0.03 / +0.001 | -0.01 / +0.001 | -0.54 / +0.002 | -0.05 |
| all three | -3.96 / +0.115 | -2.12 / +0.024 | -0.58 / +0.027 | -0.15 / +0.019 | -0.71 / +0.018 | -0.08 |

Full tables (SSIM, LPIPS VGG, scores against the per-frame render, per-region attribute variation): [table.md](canonical-appearance-probe/table.md). Per camera: [summary.json](canonical-appearance-probe/summary.json).

Open-mouth frame 049866, camera 400016. Columns: real, per-frame, colour, opacity, scale, all three, regions.

![mouth](canonical-appearance-probe/mouth_049866_400016.png)

## Reading

- **Colour is the attribute that cannot be canonical everywhere.** On skin it costs 0.14 dB. In the mouth interior it costs 4.6 dB: the teeth vanish into a grey average. In the eye openings it costs 1.8 dB, from gaze and blinks. The mouth-interior "geometry" is planar faces across the opening, so its texels show whatever is between the lips on each frame. Their colour std over the take is 0.117, against 0.020 on skin.
- **Opacity can be per subject on the face, but not in the mouth.** Eyelids lose +0.02 dB (nothing), other skin -0.01 dB, mouth interior -0.55 dB (SSIM -0.029, the teeth fade). So on this take, the disagreement between URAvatar (per-subject opacity) and RGCA and BecomingLit (per-frame opacity) only matters in the mouth.
- **Scale can be canonical on the face.** It costs nothing in any face region.
- **Opacity's and scale's losses fall outside the face regions.** Covered loses -0.40 dB with opacity and -0.54 dB with scale while every face region is flat, so the loss lies in covered pixels outside the four regions: hair, ears, neck and the face's silhouette. This is inferred: those areas have no region of their own here.
- **JOD hardly moves:** at most -0.08 against the real footage. Freezing removes per-frame flicker, but at this baseline (6.07 JOD) the loss of detail matters about as much, so neither wins.

## Caveats

- One subject and one take.
- The model is out of domain on Multiface: 13.86 dB masked overall, 23.3 dB on the covered pixels.
- The take is a sentence. There is no deliberate blink or expression, so the eyelid result may understate what a blink costs.
- The mean is pooled over the frames being scored.

## Rerun

`configs/match/probe_canonical_appearance_multiface_SEN_a_good_morrow.gin` (about 6 min on the 4090).
