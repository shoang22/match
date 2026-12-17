# How feed-forward 4D and dynamic-human models evaluate

Question: how do feed-forward (generalisable) 4D reconstruction models evaluate, and what does that change for the evaluation protocol of feed-forward 4D MATCH on Multiface? Feed-forward 4D MATCH reads every frame of one calibrated multi-view take in one pass and outputs a canonical Gaussian texture plus per-frame geometry.

This extends `docs/research/4d-evaluation-protocols.md` on branch `research/4d-evaluation-protocols`. That note covers per-scene 4D methods (N3DV, Technicolor, Panoptic, 4DGaussians, STG and others), head benchmarks (NeRSemble, GaussianAvatars, Multiface) and tracking metrics (PointOdyssey, TAP-Vid, Shape of Motion, ToFu, FlowFace, Topo4D). None of that is repeated here.

Sources are papers on arXiv, read in their HTML versions (id, section, table), and official repos read at a pinned commit (`repo@sha path:line`). Repos read: facebookresearch/4DGT@7844e00, nv-tlabs/L4GM-official@b857d67, chenguolin/MoVieS@77262fa, DSL-Lab/StreamSplat@5d686e9, aigc3d/PointSplatV2@c2634e5 (README and assets only, no code), Mars-tin/fast-spatial-mem@499464e (a non-official 4D-LRM reimplementation), KAIR-BAIR/dycheck@ddf77a4. BTimer, DGS-LRM, Avat3r, GIGA, NoPo4D and FA-LAM have no evaluation code that I could find. Anything I could not confirm is marked **unverified**.

The short version: none of the released feed-forward repos ships its benchmark evaluation code. 4DGT says so outright ("The full evaluation and inference on other datasets is still a work in progress", `4DGT@7844e00 readme.md:145`). So LPIPS backbones and SSIM settings for paper numbers are mostly unverified, and what the code shows is the training/validation logging path.

## 1. Methods, one by one

### 1.1 4DGT (Xu et al., Meta, arXiv 2506.08015v2, NeurIPS 2025)

Monocular posed video in, 4D Gaussians with lifespans out, rolling 64-frame windows.

- **Split.** Held-out sequences, held-out time and, on DyCheck only, held-out cameras. "All comparison experiments are conducted on 128-frame subsequences ... with 64 frames used as input and the remaining 64 frames used for testing" at 504×504 "or a similar pixel number" (Sec. 5, Metrics). For DyCheck it "additionally compare[s] the rendering results on the provided test view cameras" (Sec. 5). Training data is 99.15% of sequences of each training dataset; the rest is held out (App. A.3). Test sets: ADT (4 subsequences, used as the validation set), TUM (3), DyCheck (all 6 sequences with 3 views), and an "Aria" set of EgoExo4D (3), AEA (1) and Hot3D (1) held-out sequences (App. A.3). Nymeria has 2 held-out sequences listed but they are not in the Aria column.
- **Metrics.** PSNR and LPIPS only; SSIM is a training loss, not reported (Sec. 3.3, Sec. 5). Depth RMSE and normal angle error. For EgoExo4D and DyCheck, the "GT" depth and normals are expert-model predictions on the GT image (Fig. 3 caption). LPIPS backbone for evaluation is not stated. The training loss class supports alex, vgg and squeeze (`4DGT@7844e00 tlod/loss/perc_loss.py:20-31`); which one evaluation used is **unverified**. DyCheck uses the covisibility mask "following Shape-of-Motion and DyCheck" (App. A.3).
- **Temporal / motion.** No flicker, JOD or tracking number. Optical flow and motion segmentation are shown qualitatively; the only motion number is motion-segmentation mIoU on ADT (Tab. 2d: 81.2±1.8 vs MegaSaM 77.4±4.0).
- **Per-region.** Tab. 2(c) "Evaluation on the dynamic foreground": PSNR/LPIPS/RMSE/normal on masked dynamic regions, 4DGT vs Static LRM. This is the only per-region row, and it exists to show that a static model's full-frame score hides failure on moving content.
- **Baselines.** L4GM (feed-forward 4D), a Static-LRM they trained themselves on the same real data, per-frame expert depth/normal models, MonST3R with GT poses, and Shape of Motion as a grey "reference for optimization-based methods" (Tab. 1 caption), with manual dynamic masks and preprocessing time counted. CAT4D, BTimer and "Pred. 3D Repr." are skipped for lack of code (Sec. 5). The ablation (Tab. 2a) includes a **"Per-frame [43]"** LRM trained in the same setting: PSNR 10.07/12.10 (ADT/DyC) vs 26.45/15.86 for the full stage-one model.
- **Checkpoint/validation.** ADT subsequences "for validating reconstruction performance" (App. A.3), and ADT is also a reported test column. No separate checkpoint rule is stated.
- **Success framing and statistics.** "On-par" with SoM at "3 orders of magnitude faster" (Sec. 5). Tab. 3 adds a 10-second fine-tune (Ours_tune10s) that the paper says beats all optimisation baselines. It does on PSNR, LPIPS and depth, but it trails the 2DGS-augmented SoM on normal error (19.25 vs 18.46). Tab. 1 and Tab. 3 report ± values whose meaning is never defined (**unverified**: likely std over sequences). Timing is per frame (25 ms/f vs 60,000 ms/f for SoM in Tab. 3).

### 1.2 BTimer, "Feed-Forward Bullet-Time Reconstruction" (Liang et al., NVIDIA, arXiv 2412.03526)

Predicts a full 3DGS frozen at a "bullet" timestamp from up to 12 context frames.

- **Split.** Held-out cameras on public benchmarks only. DyCheck: iPhone frames as context, "the 2 other stationary cameras for evaluation (totaling 3928 images of resolution 360×480)" (Sec. 4.2.1). NVIDIA Dynamic Scenes: round-robin input over 12 cameras following DynNeRF, scored "at the first camera view but at different timestamps" (Sec. 4.2.1). For long videos, each bullet time uses that frame plus the remaining context frames spread uniformly over the whole video (Sec. 3.1). "We make sure that none of the testing scenes ... is included in the training datasets" (Sec. 4.1).
- **Metrics.** DyCheck: "masked PSNR, SSIM and LPIPS following the benchmark protocol" (Sec. 4.2.1). NVIDIA: PSNR and LPIPS at 480×270 (Tab. 1 caption). The DyCheck protocol's own code uses AlexNet LPIPS with `spatial=True`, multiplies both images by the covisibility mask and averages the LPIPS map inside the mask (`dycheck@ddf77a4 dycheck/core/metrics/image.py:165, 200-206`); PSNR is a masked mean of squared error (`image.py:30-46`); SSIM uses max_val 1, 11-tap Gaussian, σ 1.5 (`image.py:49-55`). Whether BTimer ran that code is **unverified**.
- **Temporal, tracking, per-region.** None. The paper says correspondences "are implicitly modeled by the neural network, and our pixel-aligned Gaussian representation cannot represent temporal deformations" (Sec. 5, Limitations). There is nothing to track.
- **Baselines.** Per-scene methods (TiNeuVox, NSFF, T-NeRF, Nerfies, HyperNeRF on DyCheck; HyperNeRF, DynNeRF, RoDynRF, 4D-GS, Casual-FVS on NVIDIA), PGDVS as "pseudo-feed-forward", and a Depth Warp baseline. Baseline numbers appear to be copied from earlier papers (**unverified**; not stated).
- **Success framing.** Rank among per-scene methods: "ranking 2nd in both SSIM and LPIPS" on DyCheck, "3rd ... in terms of PSNR" on NVIDIA (Sec. 4.2.1). Reconstruction time is reported per frame because frames run in parallel. No std, no per-scene tables in the main paper.
- **Checkpoint/validation.** Not stated.

### 1.3 L4GM (Ren et al., NVIDIA, arXiv 2406.10324, NeurIPS 2024)

Object-centric video-to-4D: one monocular video plus ImageDream multi-views at frame 1, per-frame Gaussians with temporal attention.

- **Split.** Consistent4D benchmark: dynamic objects, 4 s at 8 fps, one input view, "4 videos from other viewpoints are used for evaluation" (Sec. 6.2). Training on Objaverse-4D renders. The per-object appendix table lists 7 objects (App. D, Tab. 4) while the text says eight.
- **Metrics.** LPIPS, CLIP image similarity and FVD against GT novel-view videos (Sec. 6.2). FVD is the only video-level metric in this group of papers. Backbones are not stated; the training loss uses VGG LPIPS (`L4GM-official@b857d67 core/models.py:67`). No evaluation code in the repo.
- **Temporal.** Ablation without temporal attention: the model "falls back into a 3D reconstruction model ... The reconstructed novel view videos contain visible flickering" (Sec. 6.3). The flicker is shown only in the supplementary video. Autoregressive drift is measured as per-frame PSNR vs frame index on one long animation (Fig. 6c).
- **Baselines.** Mostly copied: "Baseline results are from [15]" (GaussianFlow) (Tab. 4 caption; Tab. 1 marks copied rows with †). OpenLRM run per frame is a qualitative baseline. A 24-video user study on AMT covers in-the-wild inputs (App. G).
- **Statistics.** Per-object table (App. D). No std.

### 1.4 DGS-LRM (Lin et al., Meta, arXiv 2506.09997, NeurIPS 2025)

Posed monocular video in, per-pixel deformable Gaussians with 3D scene flow out. 24-frame window plus 4 reference frames at offsets −96, −48, +48, +96 (Sec. 4.1).

- **Split.** DyCheck iPhone (7 videos, 200-400 frames), scored on "two synchronized novel-view cameras" with DyCheck's covisibility masks (Sec. 4.1). Which frames are scored is not stated. Kubric-MV holdout with new objects and HDRIs for the ablation (Sec. 4.3).
- **Metrics.** mPSNR and mLPIPS; no SSIM. LPIPS backbone not stated. 3D tracking on PointOdyssey (13 videos, 1,000-4,000 frames) with ATE-3D, δ0.1 and δ0.2 (Tab. 2); units and threshold definitions are not given (**unverified**; likely metres, matching the 0.1 m chaining threshold in Sec. 4.2).
- **Tracking detail worth copying.** Three rows: "Native" (within one 24-frame window, ATE 0.11), "FC" (flow chaining across windows, ATE 0.21) and "FC + FV" (only points not occluded for more than 24 frames, ATE 0.15). Points lost during chaining are frozen in place and still scored (Sec. 3.4). Splitting native from chained makes the drift from stitching windows visible.
- **Per-region.** "DynMask" rows evaluate the dynamic foreground only, labelled following Shape of Motion (Tab. 1). The mask was needed because L4GM reconstructs only foreground. The masked and unmasked rows sit in one table, so cross-method comparisons mix settings (DGS-LRM 14.89 unmasked vs 11.97 masked; L4GM 5.84 masked).
- **Baselines.** D3DGS, PGDVS (per-scene, "optimized with the entire sequence"), L4GM; trackers: chained RAFT3D, lifted CoTracker, SpatialTracker. The paper points out that DyCheck's covisibility labels favour full-sequence optimisation (Sec. 4.1).
- **Checkpoint, statistics.** Not stated; no std, no per-scene table.

### 1.5 StreamSplat (Wu et al., arXiv 2506.08862v2, ICLR 2026)

Uncalibrated video stream in, online dynamic 3DGS with a bidirectional deformation field and Gaussian fusion.

- **Split.** "Official train/validation splits"; trained on CO3Dv2, RE10K, DAVIS and YouTube-VOS training sets (Sec. 4.1). Dynamic evaluation is **held-out time from the same camera**: DAVIS videos subsampled at 5- and 8-frame intervals, "compute metrics on all non-input frames" (Sec. 4.1). DAVIS has no second camera. Zero-shot DyCheck and NVIDIA novel views are in App. C (Tabs. 6, 7), 7 scenes each.
- **Metrics.** PSNR, SSIM and LPIPS "all evaluated at a resolution of 256×256" following pixelSplat and VIDIM (Sec. 4.1). In the code: LPIPS VGG (`StreamSplat@5d686e9 utils/metrics.py:23-24`), SSIM via skimage with win_size 11, Gaussian weights, data_range 1.0 (`utils/metrics.py:37-50`), PSNR on clipped [0,1] (`utils/metrics.py:12-19`). The call sites pass images already mapped to [−1,1] *and* the function sets `normalize=True`, so LPIPS sees inputs scaled twice (`model/splat_model.py:82, 97` with `utils/metrics.py:32`). These call sites are inside `compute_losses` (training logging). Whether the paper tables went through this path is **unverified**, but anyone copying this file inherits the bug.
- **Temporal.** Gaussian identity persistence is shown only qualitatively by colour-coding Gaussians from the first frame (Figs. 4, 15).
- **Baselines.** Per-scene 3D (CoDeF, Dynamic Gaussian Marbles) and 2D frame interpolators (AMT, RIFE, FILM, VIDIM); MonST3R for key frames. Some rows copied from original papers (Tab. 1 †).
- **Checkpoint, statistics.** Not stated; no std.

### 1.6 MoVieS (Lin et al., arXiv 2507.10065v2, CVPR 2026)

Monocular video in, pixel-aligned Gaussians with per-pixel 3D motion to any query time; VGGT backbone.

- **Split.** "For datasets without an official test split, we randomly sample 10% of the data as the test set" (Sec. 3.3.1). DyCheck: "13 frames of size 518×518 from a random clip of 65 frames ... and include the other two cameras for evaluation" (Sec. 4.2.2). NVIDIA: 12 round-robin input views at 379×672.
- **Metrics.** DyCheck uses covisibility-masked mPSNR, mSSIM and mLPIPS (Sec. 4.1). In code, the validation metric uses VGG LPIPS on inputs mapped to [−1,1] (`MoVieS@77262fa src/models/splatrecon.py:37, 362-366`), SSIM from `pytorch_msssim` with `data_range=1.` (`splatrecon.py:355-359`), and PSNR from the MSE averaged over all output frames of a batch item, not the mean of per-frame PSNRs (`splatrecon.py:354`). The benchmark scripts are not released, so the paper's DyCheck settings are **unverified**.
- **Tracking.** TAPVid-3D with EPE3D, δ0.05 and δ0.10 (Sec. 4.1, Tab. 3). Baseline 2D trackers are lifted to 3D with Video Depth Anything and GT intrinsics; "we normalize all predicted 3D points by their median norm before evaluation" (Sec. 4.3). Scene flow and moving-object segmentation are shown only qualitatively (Fig. 5).
- **Baselines.** Shape of Motion, Splatter-a-Video and MoSca on the same sparse 13-frame input, deliberately without dynamic masks ("no video masks for dynamic objects are used", Sec. 4.2.2), which the paper admits hurts methods that need motion segmentation. Static feed-forward rows (DepthSplat, a reimplemented GS-LRM, its own static pretrain) "for reference".
- **Checkpoint.** The training script runs validation at a schedule (`src/train_splatrecon.py:705-715`); I found no best-checkpoint selection. Final checkpoint presumably (**unverified**).
- **Statistics.** Means only.

### 1.7 4D-LRM (Ma et al., arXiv 2506.18890, NeurIPS 2025)

Posed images at arbitrary views and times in, 4D Gaussians (with time mean and variance) out. Object-centric.

- **Split.** Consistent4D objects re-rendered (first 48 frames) plus 56 held-out Objaverse4D objects (first 24 frames). Six Consistent4D objects that also appear in Objaverse were removed from training (Sec. 3.2).
- **Input setups.** Four camera regimes with 24 input views over 24 frames: alternating canonical views, frame interpolation (only even frames seen, so held-out time), two rotating cameras, random views (Sec. 3.2, Fig. 4).
- **Metrics.** PSNR, SSIM, LPIPS, "evaluated and averaged ... on 4 canonical views and 1 randomly sampled view at each frame" (Sec. 3.2). Settings not stated. The non-official reimplementation uses VGG LPIPS (`fast-spatial-mem@499464e launch_inference.py:233`) and skimage SSIM with 11-tap Gaussian, data_range 1.0 (`fsm/model/metrics.py:270-275`). Do not treat this as the authors' setting.
- **Baselines and the result that matters for us.** GS-LRM run per frame ("Per Fr.") or with all views at once ("All in"), and Shape of Motion with manual masks and 3,000 iterations (Sec. 3.2). With one view per frame, 4D-LRM wins by about 8-13 dB (Tab. 1). With **4 canonical views per frame**, per-frame GS-LRM *beats* 4D-LRM on Objaverse4D (PSNR 28.71 vs 27.84, LPIPS 0.047 vs 0.055) and roughly ties on Consistent4D (30.07 vs 30.85) (Tab. 3). Once each frame has enough views, a per-frame model is a hard image-metric baseline.
- **Statistics.** Means only. Training-time and inference-time scaling curves (Figs. 9, 10).

### 1.8 PointSplatV2 (arXiv 2612.11717)

The only paper I found that is close to our setting: **calibrated synchronized multi-view video of humans in, feed-forward 4D Gaussians out, chunk by chunk.** Code is not released (`PointSplatV2@c2634e5` holds a README and assets).

- **Split.** DNA-Rendering: 16 test sequences following prior work (Jin et al. 2025; Guo et al. 2026), "8 input views at 512×512 resolution ... evaluate novel view synthesis on the remaining 40 target views", all 150 frames (Sec. 4.1, Tab. 1 caption). Neural3DV follows FreeTimeGS's split. Trained separately per dataset. Held-out time is a separate test: inputs at t+[0,2,4,6], scoring t+[1,3,5] (App., Tab. 8).
- **Masking.** Two protocols: dynamic foreground with the same BiRefNet masks for every method (Tab. 1), and full frame (Tab. 2) (Sec. 4.1).
- **Metrics.** PSNR, SSIM, LPIPS (backbone not stated, **unverified**). Temporal: VBench "Temporal Flickering" (higher is better), computed inside the mask over the whole rendered sequence per novel view; GT-relative motion-compensated error E_mc = mean |e_{t+1} − warp(e_t, F^ref_{t+1→t})| with RAFT-Large flow on GT frames; and E_δ = mean |(Î_{t+1} − Î_t) − (I_{t+1} − I_t)| on "fixed novel views per scene" (Sec. 4.1; App. A.8). Chunk-boundary errors are scored separately on frame pairs whose source chunks differ (App. A.8, Tab. 7).
- **Warning about no-reference flicker scores.** "Optimization-based methods often overfit sparse inputs; their high Flickering scores can coincide with smooth, detail-loss renderings" (Sec. 4.3), and "Optical-flow-based flickering metrics can remain stable or increase slightly when reconstructions lose high-frequency detail" (App., robustness study).
- **Baselines.** Per-scene 4DGS and FreeTimeGS; feed-forward 3D run **frame by frame** (GPS-Gaussian, PointSplat); feed-forward 4D (L4GM and TokenGS, both retrained or fine-tuned on the same data and 8 views) (Sec. 4.1). A "no-motion" baseline renders the 4D prediction at the previous input time and compares to the held-out frame (App., Tab. 8: 21.65 vs 24.03 dB).
- **The per-frame result.** On the foreground protocol, the frame-by-frame PointSplat **beats** PointSplatV2 on every image metric (PSNR 26.98 vs 26.09, SSIM 0.885 vs 0.861, LPIPS 0.083 vs 0.094) and loses on E_mc (0.0280 vs 0.0250), primitives (284k vs 77k) and latency (Tab. 1). The paper's claim is "spatially comparable ... higher temporal stability" (Sec. 4.2). PointSplatV2 only passes PointSplat with test-time optimisation (27.85 dB, 11 s/frame).
- **Statistics.** Means only; robustness sweeps with a shared seed (App., Fig. 8).

### 1.9 NoPo4D, "No Pose, No Problem in 4D" (arXiv 2605.22190)

Unposed multi-view video in, dynamic Gaussians out.

- **Split.** "Chunks of 5 consecutive timestamps, where 4 surrounding frames serve as input context and the middle frame is held out as the target"; the target is rendered "at each input camera viewpoint" and averaged over cameras, chunks and scenes; at most 60 chunks per scene on ExoRecon, 100 elsewhere (Sec. 4.2). On N3DV, extra rows for novel cameras at moderate (5.7°-27.7°) and extreme (34.6°-71.9°) rotations (Tab. 4). So the headline metric is held-out *time* at *seen* cameras.
- **Baselines.** NeoVerse and MoVieS extended to multi-view by reconstructing each camera stream independently and aligning; DGGT retrained on the same data for a fair in-distribution row; per-scene MonoFusion, MV-SOM, Dyn3D-GS (Sec. 4.2). With a 100-step post-optimisation it beats the per-scene methods.
- **Metrics.** PSNR, SSIM, LPIPS; settings not stated. No temporal or tracking metric.

### 1.10 Avat3r (Kirschstein et al., arXiv 2502.20220v2, ICCV 2025)

Four images of an unseen person in, an animatable Gaussian head out. Animatable rather than 4D, but it sets the held-out-identity convention on Ava-256 and NeRSemble.

- **Split.** Ava-256: trained on 244 persons, 12 held out (Sec. 4.1). Evaluation samples 1,000 target expressions from the 12 persons "from different viewpoints"; NeRSemble (never trained on): 100 target images from 3 male and 3 female subjects (Sec. 4.3). Held-out camera ids are not listed.
- **Metrics.** PSNR, SSIM, LPIPS, plus AKD (PIPNet keypoints, pixels) and CSIM (ArcFace) (Sec. 4.2). All at 512×512 (Sec. 4.3); ablations at 667×667 (Tab. 2 caption). Backgrounds replaced with black using BackgroundMattingV2 (App., dataset details). HeadNeRF can only render on white, so its metrics are computed "against ground truth images with white background" (Sec. 4.3), a per-baseline compositing change. One appendix ablation (Tab. 5) has a JOD column with no stated settings (**unverified**).
- **Baselines.** HeadNeRF, InvertAvatar (published code), GPAvatar retrained on Ava-256 "in the same setting as our model" (Sec. 4.3).
- **Statistics.** Means only.

### 1.11 GIGA (Zubekhin et al., arXiv 2504.07144)

Sparse-view (1-4) videos of an unseen person plus SMPL-X in, texel-aligned Gaussian UV maps out, **each frame processed independently** (Sec. 3.1). Of everything here, this representation is the closest to MATCH's.

- **Split.** MVHumanNet ids 100000-100999 train, 101000-102386 held out, 40 test subjects; DNA-Rendering Part 2 train (400 subjects), Part 1 for validation (39 subjects); THuman2.1 per the GHG release (App. B.1). "We evaluate the generalization ability to unseen identities from held-out validation sequences" (Sec. 4.3). So the validation and test sets are the same identities.
- **Metrics.** PSNR, SSIM, "LPIPS using AlexNet features (scaled by 1000)" (Sec. 4.1). Cross-dataset row MVH→DNA (Tab. 2).
- **Temporal.** None measured. Limitations: "Future work could explore the construction of a latent space for virtual humans to improve temporal consistency" (Sec. 5).
- **Baselines.** NHP and TransHuman retrained on the same split; GPS-Gaussian retrained for a 6-view setup; GHG fine-tuned (App. C).

### 1.12 FA-LAM (arXiv 2607.20922v1)

One-shot animatable head model with an autoregressive streaming mode.

- **Split.** NeRSemble-v2: "all sequences for id 017 and 018 for evaluation"; Ava-256: one held-out identity (20210810-1306-FXN596) (App.).
- **Temporal.** Streaming 4D reconstruction on NeRSemble-v2 compares **"Framewise Reconstruction"** against autoregressive fusion with TL-STD (temporal luminance std) and TI (ITU-T P.910 temporal information), both lower-is-better and no-reference (Tab. 8). Framewise: TL-STD 8.141, TI 13.731, PSNR 24.46. Fusion: 7.253, 12.805, 25.33.
- **Statistics.** Means only.

## 2. Answers by question

### Q1. Train/test split

- **Held-out cameras.** Monocular methods inherit benchmark cameras: DyCheck's 2 stationary cameras (BTimer, DGS-LRM, MoVieS, 4DGT), NVIDIA's first camera (BTimer, MoVieS). Multi-view feed-forward methods pick their own: PointSplatV2 uses 8 inputs and 40 targets on DNA-Rendering; Avat3r and GIGA do not list ids.
- **Held-out time.** 4DGT (64 in, 64 later frames scored), StreamSplat (non-input frames at 5/8-frame spacing), NoPo4D (middle of 5), 4D-LRM (odd frames), PointSplatV2 (odd frames, appendix).
- **Held-out scenes or identities.** Standard for all. Human and head models hold out identities: 12/256 (Avat3r), 40 (GIGA, MVHumanNet), 39 (GIGA, DNA), 16 sequences (PointSplatV2), 2 ids (FA-LAM).
- **Per-scene baselines.** Almost every paper includes them (SoM, D3DGS, 4DGS, FreeTimeGS, HyperNeRF...). Footing is rarely equal. Per-scene baselines often see the whole sequence while the feed-forward model sees a window (DGS-LRM Sec. 4.1); in MoVieS they get the same sparse frames but no masks; in 4DGT SoM gets manual masks and its preprocessing time is counted. 4DGT greys SoM out as a reference rather than a competitor.

### Q2. PSNR, SSIM, LPIPS settings

- **LPIPS backbone.** Rarely stated in papers. Stated: GIGA AlexNet ×1000. In code: DyCheck AlexNet with spatial map and masked mean; StreamSplat, MoVieS and the 4D-LRM reimplementation VGG. No paper states which backbone produced its table except GIGA.
- **SSIM data_range.** Where code exists it is 1.0 (StreamSplat, MoVieS, DyCheck max_val 1). 4DGT and DGS-LRM report no SSIM at all.
- **Resolution.** Low: 256² (StreamSplat, 4D-LRM), 360×480 (DyCheck), 504² (4DGT), 512² (PointSplatV2, Avat3r), 518² (MoVieS).
- **Masking.** Four conventions in use. (a) DyCheck covisibility: images multiplied by the mask, masked mean of the spatial LPIPS map. (b) Dynamic-foreground masks: 4DGT Tab. 2c, DGS-LRM DynMask, PointSplatV2 Tab. 1 with one shared mask for all methods. (c) Black background after matting (Avat3r), with white used for one baseline. (d) Full frame (PointSplatV2 Tab. 2, NoPo4D).

### Q3. Temporal metrics

- **Video-level and no-reference:** FVD (L4GM), VBench Temporal Flickering (PointSplatV2), TL-STD and TI (FA-LAM). PointSplatV2 itself shows that flicker scores reward blur.
- **GT-relative temporal:** E_mc and E_δ (PointSplatV2 only).
- **JOD/FovVideoVDP:** only an unexplained JOD column in an Avat3r appendix ablation. No feed-forward 4D paper uses it for its headline.
- **Tracking:** DGS-LRM on PointOdyssey (ATE-3D, δ0.1/δ0.2; native vs chained), MoVieS on TAPVid-3D (EPE3D, δ0.05/δ0.10 after median-norm scaling). Both use synthetic or dataset GT tracks. Nobody measures correspondence against registered meshes. 4DGT and StreamSplat show motion only qualitatively; BTimer cannot represent it.
- **Depth/flow:** 4DGT depth RMSE and normal error (expert pseudo-GT on real data). Flow is qualitative everywhere.

### Q4. Per-region breakdowns

Only dynamic-foreground vs full frame (4DGT, DGS-LRM, PointSplatV2). I found no feed-forward paper with face-region image rows (mouth, eyes). Head models use face-specific global metrics instead (AKD, CSIM in Avat3r). A brief search of head-avatar papers turned up no per-region PSNR/LPIPS table either; FlowFace's region breakdown (covered in the earlier note) remains the closest precedent. That search was not exhaustive.

### Q5. Baselines

Three families keep appearing:

1. **A per-frame version of the same kind of model.** 4DGT's "Per-frame" ablation, 4D-LRM's GS-LRM per frame, PointSplatV2's PointSplat and GPS-Gaussian frame by frame, FA-LAM's "Framewise Reconstruction", L4GM's no-temporal-attention ablation and OpenLRM per frame.
2. **Prior feed-forward 4D, retrained on matched data where possible.** PointSplatV2 retrains L4GM and TokenGS, NoPo4D retrains DGGT, Avat3r retrains GPAvatar.
3. **Per-scene optimisation as reference or upper bound**, often with a feed-forward-plus-short-fine-tune row (4DGT tune10s, PointSplatV2 TTO, NoPo4D post-opt).

Copying numbers from earlier papers is common (L4GM, BTimer, StreamSplat).

### Q6. Checkpoint selection and validation

Mostly unstated. 4DGT names ADT as validation and also reports it as a test column. GIGA's "validation" identities are its test identities. MoVieS validates periodically in code with no best-checkpoint rule. Nobody describes a validation set disjoint from test that is used for model selection.

### Q7. Success criteria and statistics

- **Framing.** "On par with per-scene at N× faster" (4DGT, BTimer, DGS-LRM, MoVieS), ranking among per-scene baselines (BTimer), or beating feed-forward baselines plus per-scene after a short fine-tune (4DGT, NoPo4D, PointSplatV2). Against per-frame baselines, multi-view papers claim "comparable image quality, better temporal stability or compactness" (PointSplatV2 Sec. 4.2, FA-LAM Tab. 8). None sets a margin in advance.
- **Statistics.** Means over a handful of scenes (6-16) or identities. ± appears only in 4DGT (undefined). Per-object tables only in L4GM. No significance testing, no paired comparisons, no seeds except PointSplatV2's shared-seed perturbation study.

## 3. What this changes for our protocol

Against the proposed defaults:

1. **3 held-out cameras per held-out subject: keep.** It matches how multi-view feed-forward human and head work splits (held-out identities plus held-out cameras; PointSplatV2, Avat3r, GIGA). Two additions. First, name the camera ids and the held-out subject ids in the spec, since none of these papers lists cameras and it is the first thing a reader can't reproduce. Second, keep a validation subject disjoint from the test subjects and say it drives checkpoint selection; the literature mostly doesn't, and GIGA's validation set *is* its test set.

2. **Expect per-frame MATCH to tie or win on image metrics, and set the success criterion with that in mind.** The two closest precedents with dense views per frame both show a per-frame model matching or beating the temporal one on PSNR/SSIM/LPIPS (4D-LRM Tab. 3 with 4 views per frame; PointSplatV2 Tab. 1 with 8 views). With 12 input cameras per Multiface frame we are in that regime. I'd frame success as **non-inferiority on image metrics, with a margin fixed before running** (for example ΔPSNR ≥ −0.3 dB and ΔLPIPS ≤ +0.005 vs vanilla per-frame MATCH on the covered-pixel row; the numbers are a placeholder for us to choose), **plus superiority on the temporal and correspondence metrics**. Report per-subject rows and paired per-subject differences. With few subjects, paired differences are the only statistic worth anything, and no paper here gives one.

3. **AlexNet LPIPS headline with VGG alongside: keep.** The literature is split. DyCheck code and GIGA use AlexNet; StreamSplat and MoVieS code use VGG. Two cautions from the code. Check the input range once with a unit test: StreamSplat double-normalises (`utils/metrics.py:32` with `model/splat_model.py:82`). And compute PSNR per frame, then average, not from pooled MSE (MoVieS `splatrecon.py:354` pools).

4. **Covered-pixel white composite plus a full-mask row: keep, and use one mask for every method.** PointSplatV2 applies the same BiRefNet mask to every method; DGS-LRM mixes masked and unmasked rows in one table and the comparison falls apart. Our covered-pixel mask comes from vanilla per-frame MATCH. It must be frozen per frame and applied unchanged to the 4D model and to the temporally filtered baseline. Otherwise a method that covers fewer pixels scores on easier pixels. DyCheck's alternative (multiply by mask, then average the spatial LPIPS map inside the mask) is another legitimate convention. If we ever compare with DyCheck-style numbers, add it as a row rather than replacing the composite.

5. **FovVideoVDP 1.2.2 standard_4k at 30 fps: keep as the headline temporal metric.** It is GT-referenced, so blur does not win. PointSplatV2 shows that no-reference flicker scores (VBench Flickering) reward smooth, detail-poor renderings. The same holds for TL-STD and TI (FA-LAM). That matters for us because our second baseline is a temporal Gaussian filter, exactly the kind of method a no-reference metric would flatter. Consider adding PointSplatV2's E_δ and E_mc (`mean |(Î_{t+1} − Î_t) − (I_{t+1} − I_t)|`, and the RAFT-warped error difference) as cheap GT-relative diagnostics. They are pixel-level, easy to explain, and the only temporal metrics in the feed-forward literature that a blur baseline cannot game. Do not adopt VBench Flickering, FVD, TL-STD or TI.

6. **Tangential correspondence error vs registered meshes as headline: keep; nobody in this literature does better.** Feed-forward papers measure tracking only on synthetic or benchmark GT tracks (PointOdyssey, TAPVid-3D) with δ thresholds at 0.05-0.2 scene units. MoVieS even rescales by the median norm; we have metric calibration and should not. Our mm ladder is stricter and better grounded. Two things to borrow from DGS-LRM's tracking table. Report a "within window" vs "across the whole take" split if the 4D model processes windows internally. And state how lost or occluded texels are scored (DGS-LRM freezes and still scores them, then adds a visible-only row). Note too that vanilla per-frame MATCH *has* correspondences, because texel identity comes from the UV parameterisation. Pixel-aligned per-frame models like BTimer have none. So the correspondence comparison against per-frame MATCH is fair and meaningful, not a strawman.

7. **Accumulated drift vs optical flow: keep, and plot it against frame offset.** L4GM's per-frame PSNR against autoregressive step (Fig. 6c) and DGS-LRM's native-vs-chained gap are the only drift analyses in this group. A curve of error vs |t − t0| shows drift more clearly than one number.

8. **Per-region rows (mouth interior, eye openings, eyelids, other skin): keep, knowing they go beyond the literature.** The only region split in feed-forward 4D is dynamic foreground vs full frame (4DGT Tab. 2c, DGS-LRM, PointSplatV2). 4DGT's point stands: a full-frame score can hide failure on the content that moves. For faces, that is the mouth and eyes.

9. **Baselines: keep both, consider two cheap additions.** Vanilla per-frame MATCH is our analogue of the per-frame baseline every multi-view paper includes (4D-LRM, PointSplatV2, FA-LAM, 4DGT). The temporal filter σ=1 is a reasonable "cheap temporal fix" that I did not see elsewhere. Possible additions: (a) a grey upper-bound row, either per-take-optimised MATCH or the feed-forward output after a short fine-tune, as 4DGT, PointSplatV2 and NoPo4D all report; (b) PointSplatV2's "no-motion" check, which renders the canonical texture with geometry from the wrong frame. Option (b) is a quick sanity test that the per-frame geometry carries the motion.

10. **Held-out time: optional.** Our model reads every frame, so held-out time is not the task. A drop-alternate-frames test (4D-LRM "Frame Interpolation", PointSplatV2 Tab. 8) would show whether the model uses temporal context at all. I'd run it only as a diagnostic.

11. **Report runtime.** Every feed-forward paper reports reconstruction time, per frame or per scene, usually with preprocessing included (4DGT counts SoM's preprocessing). Report ms per frame for the 4D model and for vanilla per-frame MATCH on the same GPU.

12. **Resolution.** Feed-forward papers score at 256-518 px. Ours will be higher. State the evaluation resolution and pass FovVideoVDP frames at that resolution, as the earlier note already says.
