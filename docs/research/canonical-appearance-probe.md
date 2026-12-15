# Canonical-appearance probe (#95)

How much replay quality does per-frame MATCH lose when a Gaussian attribute is made time-independent over a take?

## Setup

- Model: pretrained per-frame MATCH (uv_res_1024, 860k), trained on Ava-256 only. No training was done for this probe.
- Takes: four Multiface sentence takes, every frame at 30 fps, each scored on its 3 held-out cameras:

  | subject | take | frames | held-out cameras | frames with blank inputs (#89) |
  |---|---|---|---|---|
  | 8870559 | `SEN_a_good_morrow_to_you_my_boy` | 123 | 400016, 400028, 400042 | 3 |
  | 5372021 | `SEN_a_good_morrow_to_you_my_boy` | 138 | 400016, 400028, 400042 | 2 |
  | 002645310 (150-camera rig, long hair) | `SEN_a_good_morrow_to_you_my_boy` | 98 | 400401, 400300, 400501 | 21 |
  | 002914589 | `SEN_boy_youre_stirrin_early_a_sleepy_voice_said` | 136 | 400016, 400013, 400042 | 0 |

- Variants: colour, opacity or scale replaced by each texel's arithmetic mean over every frame of the take (of the activated value), then all three at once. Position and rotation stay per frame.
- Regions: a pixel belongs to a region when at least 0.5 of its blending weight in the *per-frame* render falls on that region's texels, and the per-frame render covers it (alpha >= 0.5). Every variant is scored on the same pixels.
  - mouth interior: vertex group `mouth`, the faces spanning the mouth opening
  - eye openings: vertex group `eyes`
  - eyelids: `left_eye_region` and `right_eye_region` from `vertex_masks2_ava.npz`, minus the eye openings. This is skin within about 11 mm of the opening.
  - other skin: `fitting_region_skin` minus the eyelids, lips included
  - covered: the foreground the render covers. It includes hair, ears and neck, which have no region of their own.
  - overall: the foreground mask, as in the sequence evaluation's headline scores
- Metrics:
  - Masked PSNR. SSIM and LPIPS (VGG and Alex) are computed as maps over the whole foreground, then averaged over the region.
  - Each variant is scored twice: against the real image, and against the per-frame render. The second isolates the freeze from per-frame MATCH's own error.
  - JOD: FovVideoVDP 1.2.2, `standard_4k`, not foveated, 30 fps, both videos composited onto white with the mask.

The take mean includes every frame being scored, so it is the best case for a canonical texture pooled over the take.

## Results

PSNR change from per-frame MATCH, against the real images. The range runs over the four takes.

| frozen | mouth interior | eye openings | eyelids | other skin | covered | JOD |
|---|---|---|---|---|---|---|
| per-frame MATCH (absolute) | 26.2 to 30.6 | 22.1 to 26.4 | 26.3 to 30.6 | 27.8 to 30.0 | 21.6 to 25.3 | 5.03 to 6.54 |
| colour | **-3.17 to -4.63** | **-0.55 to -1.97** | -0.10 to **-1.88** | -0.07 to -0.33 | +0.02 to -0.93 | -0.02 to -0.13 |
| opacity | -0.41 to -1.21 | +0.05 to -0.06 | +0.02 to -0.08 | +0.00 to -0.01 | -0.18 to -1.57 | +0.01 to -0.06 |
| scale | +0.25 to -0.49 | +0.05 to -0.02 | +0.03 to -0.03 | -0.00 to -0.04 | -0.21 to **-3.30** | -0.00 to **-0.39** |
| all three | -2.69 to -4.61 | -0.64 to -2.30 | -0.08 to -1.91 | -0.07 to -0.35 | -0.30 to -3.29 | -0.00 to -0.25 |

Per take, with SSIM, LPIPS and attribute variation: [cross_take.md](canonical-appearance-probe/cross_take.md). Each take's full table: `canonical-appearance-probe/table_<take>.md`. 8870559 per camera: [summary.json](canonical-appearance-probe/summary.json).

Open-mouth frame of 8870559 (049866, camera 400016). Columns: real, per-frame, colour, opacity, scale, all three, regions.

![mouth](canonical-appearance-probe/mouth_049866_400016.png)

002645310 frame 030106, camera 400300. Columns: real, per-frame, scale frozen, regions. With scale frozen, the long hair below the head turns patchy.

![hair](canonical-appearance-probe/hair_002645310_030106_400300.png)

## Reading

- **Colour cannot be canonical in the mouth interior or the eye openings.** All four takes agree.
  - Mouth interior: -3.2 to -4.6 dB, and the teeth turn into a grey average. The mouth-interior "geometry" is planar faces across the opening, so its texels show whatever is between the lips on each frame. Their colour std over the take is 0.08 to 0.12, against 0.016 to 0.020 on skin.
  - Eye openings: -0.6 to -2.0 dB, from gaze and blinks.
  - Eyelids: these vary by take, from -0.1 dB (5372021) to -1.9 dB (002914589, "a sleepy voice").
  - Other skin: at most -0.33 dB.
- **Opacity can be per subject on the face except in the mouth.** Eyelids and other skin lose at most 0.08 dB. The mouth interior loses 0.4 to 1.2 dB as the teeth fade. So on these takes, the disagreement between URAvatar (per-subject opacity) and RGCA and BecomingLit (per-frame opacity) only matters in the mouth.
- **Scale can be canonical on the face.** It changes every face region by less than 0.5 dB.
- **Hair needs per-frame scale and opacity.** On covered pixels, frozen scale costs 0.2 to 0.5 dB on three takes and 3.3 dB (-0.39 JOD) on 002645310. Frozen opacity costs 0.2 to 1.6 dB. The face regions stay flat in all of these, so the loss lies outside them. 002645310 has long hair: the neck and scalp texels cover hair that moves relative to the mesh, and it turns patchy when their scale is frozen. Its loss is the same on its 21 blank-input frames as on the others, so the blank frames are not the cause.
- **JOD hardly moves** except where hair breaks up: at most -0.13 for colour, and -0.39 for scale on 002645310. Freezing removes per-frame flicker, but at these baselines (5.0 to 6.5 JOD) the loss of detail matters about as much.

## Caveats

- Four sentence takes from four subjects. There is no deliberate blink or expression take.
- The model is out of domain on Multiface: 12.9 to 15.5 dB masked overall, 21.6 to 25.3 dB on the covered pixels.
- The mean is pooled over the frames being scored.

## Rerun

`configs/match/probe_canonical_appearance_multiface_<take>.gin` (about 6 to 8 min each on the 4090), then `scripts/match/probe_canonical_appearance_table.py` for the table across takes.
