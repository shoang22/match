# How 4D and dynamic-head methods are evaluated

Question (issue #92): how do 4D reconstruction and dynamic-head papers evaluate, in enough detail to copy the protocol? This covers held-out cameras per dataset, how PSNR, SSIM and LPIPS are computed, how JOD is set up, and tracking metrics for methods with persistent Gaussians. Section 6 maps all of this onto feed-forward 4D MATCH on Multiface.

This extends `docs/research/temporal-consistency-metrics.md`, which covers what JOD is, which head-avatar papers report it, and the flow-based temporal metrics. That material is not repeated here.

Sources are papers (arXiv id, section/table) and official repos read at a pinned commit (`repo@sha path:line`). Repos read: Neural_3D_Video@6fac4d2, hyperreel@c38063a, K-Planes@b4cea72, 4DGaussians@843d5ac, 4d-gaussian-splatting@121e360, SpacetimeGaussians@427abfc, HexPlane@fc99b61, mixvoxels@8c90b5b, Dynamic3DGaussians@7dbbd4d, shape-of-motion@579753e, DynOMo@1b0e384, pips2@8b5bd9e, nersemble@7a78f0c, nersemble-benchmark@e15f204, GaussianAvatars@29b0021, VHAP@6e1e770, multiface@db70c1a, FovVideoVDP@6eb1d8b, ColorVideoVDP@3f52acc. Anything I could not confirm is marked **unverified**.

## 1. Held-out cameras, frames, resolution, masks

### 1.1 N3DV / DyNeRF (Li et al. 2022, arXiv 2103.02597)

- **Held-out camera: `cam00`.** The dataset README says "cam00.mp4 is the center reference camera which we held out for testing" ([Neural_3D_Video README.md:23](https://github.com/facebookresearch/Neural_3D_Video)). The supplement calls it the "top center camera" (2103.02597, Supp. B, Fig. 9). Every repo below takes index 0 of the sorted `cam*.mp4` list.
- **Frames.** The first 300 frames (10 s at 30 fps) of each of six scenes: coffee_martini, cook_spinach, cut_roasted_beef, flame_salmon_1 (the first 10 s of a longer video), flame_steak and sear_steak. DyNeRF itself reports only flame_salmon (HyperReel 2301.02238, Tab. 2 fn. 1; K-Planes 2301.10241, Tab. 3 fn. 1, Tab. 10).
- **Frame sampling for metrics.** DyNeRF computes per-frame metrics on every 10th frame of a sequence of 300 frames or more, and JOD on the whole sequence (2103.02597, Sec. 4.1, Metrics). MixVoxels does the same (`mixvoxels renderer.py:126`). K-Planes, 4DGaussians and SpacetimeGaussians (STG) score every test frame.
- **Resolution.** Native is 2704×2028. DyNeRF says only "1K resolution" (Sec. 4.1). Later work uses **1352×1014** (half): HyperReel `conf/experiment/dataset/neural_3d.yaml:9`, K-Planes `data_downsample: 2`, STG Sec. 6.1, 4DGaussians Tab. 3, NeRFPlayer 2210.15947 Sec. 4. Exceptions: HexPlane uses 1024×768 (`hexplane/dataloader/neural_3D_dataset_NDC.py:209-211`). StreamRF writes "1352 × 1039" (2210.14831, Sec. 5.1), which looks like a typo (**unverified**).
- **Masks.** None. No paper or repo masks when scoring N3DV. STG defines a `psnrmask` but `test.py:135` uses plain `psnr`.
- **Scene and camera exclusions.** HexPlane leaves out coffee_martini as "unsynchronized" (2301.09632, Sec. 5). STG's Tab. 1 has a row for each subset convention. K-Planes and MixVoxels drop sorted camera index 12 from coffee_martini *training* (`K-Planes plenoxels/datasets/video_datasets.py:408-411`; `mixvoxels dataLoader/llff_video.py:323-326`). HyperReel's equivalent line is commented out (`datasets/neural_3d.py:81-82`).
- **Several models per video.** HyperReel and STG train six 50-frame models per 300-frame video (HyperReel README:141; STG `post.py`). Others train one model on all 300 frames.

### 1.2 Technicolor (Sabater et al. 2017)

- **Rig.** A 4×4 array of cameras at 30 fps, 2048×1088 each ([InterDigital light-field dataset page](https://www.interdigital.com/data_sets/light-field-dataset)).
- **Protocol (HyperReel, copied by STG).** Undistorted images at full resolution, 2048×1088 (2301.02238, Sec. 4.2; `hyperreel conf/.../technicolor.yaml:8`). Five scenes of 50 frames each (`technicolor.yaml:28`; frame windows in hyperreel README.md:44-48, and the same ones in `SpacetimeGaussians script/pre_technicolor.py:220-224`):

  | Scene | Frames |
  |---|---|
  | Birthday | 150-200 |
  | Fabien | 50-100 |
  | Painter | 100-150 |
  | Theater | 50-100 |
  | Trains | 150-200 |

- **Held-out camera: index 10.** Both papers' text says "second row, second column" (HyperReel Sec. 4.2; STG 2312.16812 Sec. 6.3). The code holds out index 10. In HyperReel, `val_pairs: [[2, 2]]` with `idx = row * rows + col` and rows = 4 (`technicolor.yaml:20`; `datasets/technicolor.py:178-183`). In STG, `"cam10"` (`scene/dataset_readers.py:883-884`). I checked both lines. 0-indexed, that is the third row and third column, so the text and the code disagree. **Copy the code (cam 10).** The rig's physical numbering order is **unverified**. The held-out camera is scored on all 50 frames, with no masks.

### 1.3 CMU Panoptic, as used by Dynamic 3D Gaussians (Luiten et al., arXiv 2308.09713)

- **Sequences.** Six sub-sequences of the Panoptic "sports" capture: juggle, boxes, softball, tennis, football and basketball (`Dynamic3DGaussians train.py:223`). Handstand, sway and lift are shown but not scored, because they have no 3D track GT.
- **Frames.** 150 frames at 30 fps, HD cameras only.
- **Cameras.** 31 HD cameras: 27 for training and **4 held out, ids 0, 10, 15 and 30** (paper Sec. 4; `test_meta.json` `cam_id=[0,10,15,30]` in the released `data.zip`).
- **Resolution.** Undistorted and resized to **640×360**.
- **Masks.** Used in training only. A pseudo-GT foreground mask from frame differencing feeds a segmentation loss (`train.py:93,122`). The released data has `seg/` only for the 27 training cameras. The paper says nothing about masking at scoring time. Full-frame scoring on a black background (`helpers.py:23`) is likely but **unverified**.
- **Metric code.** **No evaluation code was released.** The README's "partial code release" note promises it, and issues #41 and #49 asking for it are unanswered. The paper says only "standard PSNR, SSIM and LPIPS". The repo's `calc_ssim` (`external.py:66-97`, the 3DGS Gaussian-window SSIM) is used only for training. The **LPIPS backbone is unverified**. How held-out cameras get colour-corrected is **unverified**; training cameras have a per-camera scale and offset (`train.py:86`).
- **Reported.** Table 1, mean over 6 sequences: PSNR 28.7, SSIM 0.91, LPIPS 0.17.

### 1.4 NeRSemble (Kirschstein et al., arXiv 2305.03027)

- **Cameras.** 16 in the rig: 12 for training and **4 held out: `EVALUATION_CAM_IDS = [3, 6, 11, 15]`** (`nersemble src/nersemble/constants.py:2`, checked). Through `SERIALS` these map to 222200040, 220700191, 222200043 and 221501007 (README:113). The paper says they are spread over the rig and include extreme angles (Sec. 5, Fig. 7).
- **Sequences.** 10 sequences of 300-500 frames each, captured at 73 fps (Sec. 5). README:143-152 lists them. Sequence 124 uses timesteps 95-570 only.
- **Frames.** PSNR, SSIM and LPIPS use **15 evenly spaced timesteps** (`scripts/evaluate/evaluate_nersemble.py:42`, `np.linspace` in the dataparser). The paper says this differs from full-sequence numbers by at most 0.02 (Sec. 5.5). JOD uses **every 3rd frame of the whole sequence** (`--skip_timesteps 3 --max_eval_timesteps -1`, README:121-124).
- **Resolution.** Downsampled 2× to **1604×1100 (H×W, portrait)** (Sec. 5.1; `downscale_factor: int = 2`, `nersemble_dataparser.py:46`).
- **Masks.** Background Matting v2 (ResNet101) gives alpha maps (Sec. 5.1). GT background is set to white (Sec. 5.4.4; `foreground_only=True`, `alpha_channel_color='white'`, dataparser:54,59). Sec. 5.5 says "All metrics are evaluated on a per-frame basis after blending predictions with the alpha masks." The code reports two variants. The plain one scores the prediction against white-background GT. The masked one composites **both** prediction and GT onto white with the soft alpha, `alpha*img + (1-alpha)` (`nersemble_instant_ngp.py:471-490`; `evaluate_nersemble.py:157-164`). Which variant fills the README table is **unverified**.

### 1.5 NeRSemble benchmark (2025)

The public repo has no evaluation code; scoring is server-side. Settings below come from the repo constants and archived benchmark pages. The live site returned 503 when I checked, so I used Wayback snapshots.

- **Dynamic novel-view track.** Five sequences (388 GLASSES, 422 EXP-2-eyes, 443 FREE, 445 EXP-6-tongue-1, 475 HAIR). 13 cameras for training and **3 held out: 222200046, 222200037 and 222200039** ("left, center, right") (`nersemble-benchmark constants.py:60-68`; README:48). Submissions are 1604×1100 mp4 at crf 14, 73 fps (`submission_data.py:51,68,185`). Training images come with the background already white. The [benchmark page](https://web.archive.org/web/20250325151850/https://kaldir.vc.in.tum.de/nersemble_benchmark/benchmark/nvs) says: "the video metric JOD is evaluated at half-resolution at 24.3fps and the image metrics are evaluated every 10th frame. Evaluation is carried out on GT images with resolution 1604x1100." The LPIPS backbone, SSIM implementation, JOD display model and scoring mask are **unverified**.
- **Mono FLAME avatar track.** Trained on camera 222200037. Scored on that camera plus 222200046, 220700191 and 222200039, at 512×512 and 24.3 fps, with metrics on every 3rd frame. Metrics are PSNR, SSIM, LPIPS, JOD, AKD and CSIM ([archived page](https://web.archive.org/web/20250325135801/https://kaldir.vc.in.tum.de/nersemble_benchmark/benchmark/mono_flame_avatar)). The LPIPS backbone and JOD settings are **unverified**.

### 1.6 GaussianAvatars on NeRSemble (Qian et al., arXiv 2312.02069)

- **Data and split.** 9 subjects at 802×550 (Sec. 4.1). For novel-view synthesis, it trains on 15 of 16 cameras and renders the training sequences from the held-out one. The paper does not name the held-out camera. The authors' later preprocessing (VHAP) holds out camera index 8, "front-view of the NeRSemble dataset" (`VHAP vhap/export_as_nerf_dataset.py:561-567`). The last 30% of timesteps are test frames (`train_ratio=0.7`). Whether the 2023 numbers used the same split is **unverified**.
- **Masks.** BGMv2 plus a cut below a line fitted to the bottom FLAME vertices (Supp. B). Metrics are computed on full white-background frames.
- **LPIPS.** The two code paths disagree. `metrics.py:74` passes `net_type='vgg'`. `train.py:296`, which README:90 points to for metrics, uses the default `'alex'`. I checked both lines. Which one produced Table 1 is **unverified**.

### 1.7 Multiface (Wuu et al., arXiv 2207.11243)

- **Capture.** Mugsy v1 has 40 colour and 50 monochrome cameras; Mugsy v2 has 160 colour cameras. The release is 30 fps at 2048×1334, colour cameras only: 39 for v1 and 147 for v2 (Sec. 3.2, 3.5, Table 2; `documentation/CAMERA_VIEW.md:7-26`).
- **No official held-out-camera split.** The released `camera_configs/*.json` use the full camera set for both train and test, and `test.py` builds the same "full" split when none is given (`test.py:436-463`). The paper's camera-ablation test cameras are only red dots in Fig. 6, without ids. The only held-out-camera example is `documentation/QUICK_START.md:50-61`, with 30 train and 9 test cameras, and it lists 400026 in both.
- **The default split holds out expressions.** `test_segment.json` holds out `["EXP_ROM", "EXP_free_face"]` (checked).
- **Repo metrics are not a benchmark.** `test.py` reports vertex MSE on mean/std-normalised vertices, texture MSE, and optional screen MSE (off by default). It first runs 8 passes that update colour correction and encoder weights on the test data, then reports the minimum loss (`test.py:172-192, 270-316`). The paper reports a "pixel intensity difference" plot (Fig. 7), not PSNR or SSIM.
- **Meshes.** Tracked per frame with **one shared topology of 7,306 vertices**, so vertex *i* corresponds across frames. No vertices inside the eyes or mouth (Sec. 3.4; `documentation/DATASET_ASSET.md:10`). The pipeline is PatchMatch reconstruction, then keypoints, then model-free tracking on a subset, then PCA-model tracking on all frames. **No tracking-accuracy figure is published.** Mesh units are not stated. Our local KRT files put cameras about 1,000-1,150 units from the origin, which suggests millimetres (**inferred, unverified**).
- **What is on disk here.** Subject `m--20180406--0000--8870559--GHS` has 40 cameras in `KRT`, but each take has images for **15 cameras**. Frames are 1334×2048 PNGs (W×H) and ~123 frames per take. Frame ids step by 3, in both our copy and the release's `frame_list.txt`. That fits 90 fps capture released at 30 fps (Table 2 lists 30/90 fps), but **unverified**.

## 2. PSNR, SSIM and LPIPS settings

### 2.1 Per paper

| Paper | PSNR | SSIM implementation | D-SSIM | LPIPS backbone and input | Mask at scoring |
|---|---|---|---|---|---|
| DyNeRF | not stated | skimage with data_range 2, per HyperReel Supp. C.3 | reported | backbone not stated | none |
| HyperReel | skimage, data_range 1 (`metrics.py:30`) | skimage, 11-px Gaussian, data_range 1 (`metrics.py:35`) | — | **Alex** (Supp. C.2); helper rescales to [-1,1] (`metrics.py:54-57`) | none |
| K-Planes | max 1 | mip-NeRF Gaussian, 11 px, σ 1.5, valid conv (`metrics.py:42-92`) | — | **Alex**, `normalize=True` (`metrics.py:132-137`) | none |
| HexPlane | | pytorch_msssim | (1−MS-SSIM)/2 (Supp. 7.1) | **Alex** (Supp. 7.1) | none |
| MixVoxels | | skimage, default window, no data_range (`renderer.py:128`) | (1−SSIM)/2 (`renderer.py:192`) | Alex and VGG | none |
| 4DGaussians | | 3DGS Gaussian SSIM | (1−MS-SSIM)/2 (`metrics.py:74-79`) | Alex and VGG both computed; paper does not say which is reported. Inputs in [0,1], not rescaled | none |
| Real-time 4DGS | | 3DGS SSIM; torchmetrics MS-SSIM, data_range 1 (`utils/loss_utils.py:66`) | MS-SSIM based (Tab. 1 fn. 2) | **Alex** (Sec. 4.2); no LPIPS eval code | none |
| STG | max 1, output clamped (`test.py:131`) | "SSIM" = 3DGS Gaussian (`test.py:133`); "DSSIM2" path = skimage default, no data_range (`test.py:142`) | DSSIM1 / DSSIM2 = (1−SSIM)/2 at data_range 1 / 2 (Sec. 6.1) | **Alex** reported, VGG also computed; [0,1] fed to lpipsPyTorch, which expects [-1,1] (checked) | none |
| Dynamic 3D Gaussians | max 1 | 3DGS Gaussian (training code only) | — | **unverified** | probably none, **unverified** |
| NeRSemble | torchmetrics, data_range 1.0 | torchmetrics defaults: Gaussian 11, σ 1.5, **data_range inferred from the data** (`nersemble_instant_ngp.py:158-160`, checked) | — | **Alex** (torchmetrics default), `normalize=True` | composite on white, plain and masked variants |
| GaussianAvatars | | 3DGS Gaussian, 11, σ 1.5 (`utils/loss_utils.py:23-41`) | — | VGG in `metrics.py`, Alex in `train.py`, **unverified** which is reported | white background, no extra mask |

### 2.2 Where the numbers stop being comparable

1. **D-SSIM is (1−x)/2 everywhere, but x varies.** It is SSIM in MixVoxels and STG and MS-SSIM in HexPlane and 4DGaussians. STG's conversion of HyperReel's SSIM 0.927 into DSSIM1 = 0.036 only works with (1−SSIM)/2.
2. **SSIM data_range.** DyNeRF used skimage with data_range 2, which inflates SSIM (HyperReel Supp. C.3), so STG reports both. skimage up to 0.19 silently picks data_range 2 for float input; skimage 0.21 and later raises an error unless `data_range` is passed. torchmetrics with `data_range=None` infers max−min from the images. **Set data_range = 1 explicitly.**
3. **SSIM window and padding.** At least four implementations are in use: skimage (7-px uniform or 11-px Gaussian), mip-NeRF valid convolution, 3DGS same padding, and MS-SSIM.
4. **LPIPS input range.** `lpips` with `normalize=True` (K-Planes, NeRSemble via torchmetrics) and HyperReel's ×2−1 helper are correct. 3DGS-derived repos (STG, 4DGaussians, probably Real-time 4DGS) feed [0,1] into a network whose scaling layer expects [-1,1], so their LPIPS is off-convention.
5. **LPIPS backbone.** In this literature it is mostly **AlexNet**: HyperReel, K-Planes, HexPlane, Real-time 4DGS, STG and NeRSemble. GaussianAvatars is ambiguous, and NeRFPlayer reports both (2210.15947, Tab. 6). Our `metric_util.masked_lpips` defaults to VGG, to match MATCH's training loss.
6. **Masking.** Dynamic-scene benchmarks (N3DV, Technicolor, Panoptic) score full frames. Head benchmarks composite onto white with a matting alpha. NeRSemble composites both prediction and GT. Our `masked_psnr`, `masked_ssim` and `masked_lpips` instead average over foreground pixels only. That is a third convention and gives different numbers from compositing on white, because background pixels count in the white-composite case.

## 3. JOD setup

### 3.1 What each paper did

| Paper | Implementation | Display | fps | Frames | Mask | Source |
|---|---|---|---|---|---|---|
| DyNeRF | FovVideoVDP (cited) | **not stated** | not stated | whole sequence | not stated | 2103.02597 Sec. 4.1, Tab. 2; no eval code released |
| K-Planes | `fvvdp` CLI on lossy mp4 (`mp4v`) | `standard_fhd` | 30 | whole test video | none | `plenoxels/ops/image/metrics.py:140-150`, `io.py:63-64`; off by default, not in the paper |
| MixVoxels | `fvvdp` CLI; prediction mp4 at imageio quality 10, GT re-encoded lossless and resized to 1360×1024 | `standard_fhd` | 30 | all 300 frames | none | `eval/main_jod.py:24,41-53`; `renderer.py:148,166-175` |
| HexPlane | "default settings" | probably `standard_4k`, the CLI default (**inferred, unverified**) | | | | 2301.09632 Supp. 7.1; no JOD code |
| NeRSemble | `pyfvvdp` Python API, unpinned | **`standard_4k`**, non-foveated | **73/3 = 24.33**, floor 4.1 | every 3rd frame, whole sequence, one JOD per held-out camera, mean over 4 cameras and 10 sequences | composite both onto white (masked variant) | `evaluate_nersemble.py:48,208-236` (checked); Sec. 5.6 |
| NeRSemble benchmark | FovVideoVDP | **unverified** | 24.3 | "half-resolution" | **unverified** | archived benchmark page |
| Avat3r | JOD in Supp. Tab. 5 only, at 667×667 | **unverified** | | | | 2502.20220; no VDP citation |

NeRSemble's call is `pyfvvdp.fvvdp(display_name='standard_4k', heatmap='threshold')` and then `predict(pred, gt, dim_order="FHWC", frames_per_second=max(4.1, evaluation_fps))` on uint8 frames. The fps is the true playback rate of the frames passed: the 73 fps capture with every 3rd frame kept gives 24.3 fps. Why the floor is 4.1 is not stated. FovVideoVDP's temporal filter length is `ceil(250 / (1000/fps))` (`fvvdp.py:228`), which drops to one tap at 4 fps or below, and the 15-frame mode would otherwise pass about 2-3.6 fps. That reading is mine.

### 3.2 What the tool does (FovVideoVDP 1.2.2, ColorVideoVDP 0.5.7)

- **Versions.** pyfvvdp is at 1.2.2 (`setup.py:8`). There is no FovVideoVDP v2. The v1.1.1 release notes say "FovVideoVDP v1.1 will return JOD values that are different than v1.0 … it is important to mention the version number when reporting the results". ColorVideoVDP (pycvvdp 0.5.7) is a separate model with its own calibration; v0.4.0 changed the masking model and calibration. Do not compare FovVideoVDP JOD with ColorVideoVDP JOD.
- **API.** `pyfvvdp.fvvdp(display_name="standard_4k", foveated=False, ...)` and `.predict(test, ref, dim_order="BCFHW", frames_per_second=0)` (`fvvdp.py:59,181`). ColorVideoVDP has the same shape (`cvvdp_metric.py:95,270`). `frames_per_second=0` means the input is an image.
- **Display geometry sets pixels per degree, not the image size.** `standard_4k` gives 75.4 ppd. An image smaller than the display is shown 1:1 in the centre at native pixel pitch. Nothing is resized unless the CLI's `--full-screen-resize` is used (README:54,73).
- **No region mask input.** "Mask" in the code means visual contrast masking. Since v1.2.1, alpha channels are ignored. To restrict JOD to the head, composite both videos onto a constant background first, as NeRSemble does.
- **Standard displays** (`pyfvvdp/fvvdp_data/display_models.json`; ColorVideoVDP's file has the same two entries):

  | Model | Resolution | Diagonal | Distance | Peak | Contrast | Ambient |
  |---|---|---|---|---|---|---|
  | `standard_4k` | 3840×2160 | 30" | 0.7472 m | 200 cd/m² | 1000:1 | 250 lux |
  | `standard_fhd` | 1920×1080 | 24" | 0.6 m | 200 cd/m² | 1000:1 | 250 lux |

  Both READMEs recommend one of these "for comparable results".

## 4. Tracking metrics for persistent Gaussians

| Paper | GT | Error | Units | Thresholds | Gaussian ↔ point association | Frames |
|---|---|---|---|---|---|---|
| **Dynamic 3D Gaussians** (2308.09713 Sec. 4) | Panoptic's triangulated face and hand keypoints (Simon et al. 2017). One random face keypoint and one per hand per person, manually checked, leaving 21 3D tracks. Projected into about 18 cameras each, giving 371 2D tracks. GT tracks not released | PointOdyssey metrics: median trajectory error (MTE), position accuracy δ, survival | 3D cm; 2D px normalised to 256 | 3D δ at **1, 2, 4, 8, 16 cm**; survival within **50 cm**. 2D thresholds not stated (**unverified**) | The point is attached to the Gaussian with the highest influence at it, or to background if that influence is below 0.5. Pixels are unprojected via the "median" depth (author, repo issue #20) | all 150 frames, queried at frame 0. Ours: 3D MTE 2.21 cm, δ 71.4, survival 100 |
| PointOdyssey (2307.15055 Sec. 5.2), the source of those metrics | synthetic | δ_avg as in TAP-Vid; MTE = per-track median, then mean over tracks; survival = fraction of frames before first failure | px at 256² | δ {1,2,4,8,16}. Failure at 50 px in the paper but **16 px** in the code (`pips2 test_on_pod.py:137`); δ excludes frame 0 | — | |
| DynOMo (2409.02104), same Panoptic benchmark | provided annotation file, provenance not stated | as above | 2D px, 3D cm | 2D δ {1..16} px, survival 16 px; 3D δ {1..16} cm, survival 50 cm (`trajectory_evaluator.py:172-179`) | nearest projected visible Gaussian to the query pixel (Eq. 8) | frame-0 queries |
| Shape of Motion (2407.13764 Sec. 4.1; `scripts/evaluate_iphone.py`) | DyCheck iPhone 2D keypoints lifted with lidar depth | 3D EPE (mean over co-visible keypoints per ordered frame pair); δ_3D; 2D AJ, <δ_avg, OA | m | δ_3D **5 cm, 10 cm**; 2D at 4-64 px at full resolution (L338) | alpha-blended Gaussian means at the query pixel (Eq. 5), after a Sim(3) alignment | all ordered pairs of annotated frames |
| TAP-Vid (2211.03726 Sec. 4.3) | human-annotated 2D | OA, <δ^x_avg over visible points, AJ = TP/(TP+FP+FN) | px at 256² | **1, 2, 4, 8, 16 px** | — | "first" or "strided" queries |
| TAPVid-3D (2407.05921 Sec. 3.3, App. 10) | the Panoptic split is Dynamic 3D Gaussians' fitted Gaussians: nearest centre to the unprojected query | APD_3D, 3D-AJ, OA, after median rescaling | m | depth-adaptive Z·δ_2D/f with δ_2D ∈ {1..16} px; fixed alternative 1, 4, 16, 64, 256 cm | nearest Gaussian centre | 150-frame clips |
| **FlowFace** (2404.09819 Sec. 3.3, App. C), on **Multiface** | Multiface registered meshes, 86 sequences, 10 subjects | screen-space motion error (SSME): EPE between GT and predicted mesh-rendered flow over windows h = 1..30, per face region; plus Chamfer distance after rigid alignment | px; mm | none; reported per region (face, mouth, nose, eyes, ears) | topology-free | whole sequence |
| **ToFu** (2110.02948 Sec. 4.1) | artist-registered meshes in the same topology | **correspondence accuracy = vertex-to-vertex distance**, median | mm | none (median 1.97 mm) | vertex index | test set |
| Topo4D (2406.00440 Sec. 4.2): one Gaussian per mesh vertex | MVS scans | mesh-to-scan distance (geometry, not correspondence); RMSE between adjacent frames for stability | mm | % of vertices under **0.2, 0.5, 1, 2, 3 mm** | Gaussian = vertex | own data |

GaussianAvatars, Gaussian Head Avatar, SC-GS and DG-Mesh report no tracking or correspondence number. DG-Mesh shows correspondence only qualitatively.

Three conventions come out of this:

- **Association is fixed once and kept.** Track identity is Gaussian identity (Dynamic 3D Gaussians, TAPVid-3D) or vertex index (ToFu). Nobody re-associates per frame.
- **The error is a per-track median, then a mean over tracks (MTE), plus accuracy at a doubling threshold ladder.** Dynamic-scene papers use 1-16 cm, or 1-16 px at 256². I found no paper that reports face tracking as "% of points under N mm". The mm thresholds on faces (Topo4D at 0.2-3 mm, Pixel3DMM's Recall@2.5 mm in 2505.00615) are geometry metrics.
- **Survival thresholds disagree between paper and code** (50 vs 16 px). State the threshold.

## 5. Settings a spec could copy

These follow the closest precedent, NeRSemble, which is a multi-view head capture with held-out cameras and JOD. Each choice has to be stated in the spec, because papers disagree on every one of them.

1. **Image metrics.** PSNR with peak 1. SSIM with an 11×11 Gaussian window, σ 1.5, **data_range 1 set explicitly**, on images in [0,1]. LPIPS from the `lpips` package with **AlexNet** and `normalize=True` (inputs in [0,1]), because that is what NeRSemble, HyperReel, K-Planes and STG report. Report VGG next to it, since MATCH trains with VGG LPIPS. Do not use 3DGS-style lpipsPyTorch on [0,1] inputs.
2. **Masking.** Report two variants, as NeRSemble's code does: (a) prediction and GT both composited onto white with the soft alpha (`a*img + (1−a)`), full frame; (b) our foreground-only average (`masked_*`). Name them, because the numbers differ.
3. **Frames.** Image metrics on every frame of the take, which is cheap at about 120 frames, or on every 10th frame if cost matters. JOD on the whole take.
4. **JOD.** FovVideoVDP via `pyfvvdp`, **pinned and reported (1.2.2)**, `display_name='standard_4k'`, `foveated=False`, `predict(pred_uint8, gt_uint8, dim_order="FHWC", frames_per_second=<true playback fps of the frames passed>)`. Pass frames already composited onto white, at the evaluation resolution with no resize. Compute one JOD per held-out camera, then take the mean over cameras and takes. Report `standard_fhd` as well only if comparing with K-Planes or MixVoxels numbers. Don't mix in ColorVideoVDP.
5. **Held-out cameras.** For N3DV use cam00. For Technicolor use cam 10, all 50 frames. For Panoptic use 0, 10, 15 and 30. For NeRSemble use [3, 6, 11, 15] (paper) or 222200046, 222200037 and 222200039 (benchmark). **Multiface has no standard split, so the spec must name its own held-out camera ids** (Section 6).
6. **Correspondence error.** Fix each texel's assigned surface point (a vertex, or a triangle with barycentrics) at the first frame or by construction. Per frame, take the Euclidean distance in mm between the texel's predicted 3D position and that point on the registered mesh. Report the per-texel median over frames averaged over texels (the MTE analogue), the mean (comparable with Shape of Motion and ToFu), and accuracy at **1, 2, 4, 8 and 16 mm**. That ladder is our adaptation of Dynamic 3D Gaussians' cm ladder, not a published face convention. Break it down by region, as FlowFace does on Multiface.

## 6. Consequences for feed-forward 4D MATCH on Multiface

- **We have to define the held-out cameras.** No official camera split exists, and the repo's default split holds out expressions. Only 15 of the 40 calibrated cameras have images on disk for our subject. So the held-out set comes from those 15, or more cameras must be downloaded. Copying NeRSemble's pattern means a few cameras spread over the rig, including at least one extreme angle and one near-frontal.
- **JOD fps for Multiface is probably 30.** The release is 30 fps, and the frame ids step by 3, which fits 90 fps capture (**unverified**). If evaluation subsamples frames, divide accordingly, as NeRSemble does with 73/3.
- **Correspondence error measures agreement with Multiface's tracker, not with the true surface.** No accuracy figure is published for the registered meshes, and they have no vertices inside the eyes or mouth. Texels there have no GT. A spec should either exclude them or report them separately, and should not read differences smaller than the registration's own error as real. That error is unpublished, so it needs an estimate, for example by checking the registered meshes against Multiface's optical flow or keypoints. This matches the map's open question about the meshes' tangential accuracy.
- **Our current LPIPS default (VGG) differs from the literature (mostly AlexNet), and our foreground-only masking differs from NeRSemble's composite-on-white.** Neither is wrong, but a comparison table against published numbers needs the literature setting.
