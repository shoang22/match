# Relightable head datasets: what exists and what we could obtain

Research for [#93](https://github.com/shoang22/match/issues/93), on the map [#90](https://github.com/shoang22/match/issues/90). Checked 2026-12-14 against dataset repos, licences and papers. Nothing was requested or signed up for. Claims marked **unverified** could not be confirmed from a primary source.

## Question

Is there varying-illumination (light stage, OLAT or similar), multi-view, dynamic-expression head data that a GMU academic could get? The map's representation keeps material separate from per-frame geometry so that relighting can be added later. This note checks that the constraint rests on data that exists.

## Answer

- **Obtainable on request, dynamic, multi-view, varying illumination:** two datasets.
  - **Goliath-4** (Meta): 4 subjects, captured in the same dome as Multiface and Ava-256, with per-frame registered meshes. Licensed CC BY-NC 4.0; access by email from an institutional address.
  - **BecomingLit** (TUM): 10 subjects, 16 frontal cameras at 72 fps. Licensed CC BY-NC 4.0; access through a request form for approved academic institutions. It ships images, calibration and light patterns only, with no meshes.
- **Obtainable but not dynamic:** **FaceOLAT** (MPI): 139 subjects with 3 or 4 held expressions each. Access is gated by registration on MPI's site.
- **Exists but not obtainable:** the data behind URAvatar (342 training subjects), and any Relightable Gaussian Codec Avatars (RGCA) subjects beyond Goliath's four. Neither paper says its data is released.
- **Plausible future relighting source:** Goliath's head captures. RGCA, Goliath's reference head model, already uses the split the map wants: one Gaussian per texel in the UV map of a tracked template, a learned material per texel, and geometry from a per-frame tracked mesh. Goliath is therefore enough to fit or fine-tune per subject. No obtainable dataset has enough dynamic, relightable identities to train a feed-forward multi-identity relighting model; Goliath has 4 and BecomingLit has 10. The Goliath authors say so themselves (see below).

## Comparison

| | Goliath-4 head | BecomingLit | FaceOLAT | URAvatar training data | Multiface (reference) | Ava-256 (reference) |
|---|---|---|---|---|---|---|
| Subjects | 4 [G1] | 10 [B2] | 139 [F1] | 345 (342 train) [U1] | 13 [M1] | 256 [G1] |
| Cameras | 172 in the dome [G2]; 144 views released per [B2]; 110 per [R1] (conflict, see below) | 16, frontal hemisphere [B2] | 40 [F1] | 110 [U1] | ~40 (v1) to ~150/160 (v2) [M1][G1] | 80 released (~170 in dome) [G1] |
| Lights | ~400 [G1] / 460 [R1][B2] | 40 [B2] | 331 [F1] | 460 [U1] | uniform [M1] | uniform [G1] |
| Illumination schedule | every 3rd frame fully lit; others a "group" light (1 light plus 4 neighbours) or 5 to 10 random lights [G1] | every 3rd frame fully lit; others OLAT [B2] | 350 conditions per take, a fully-lit frame every 21 OLAT frames [F1] | every 3rd frame fully lit; others groups of 5 or random lights [U1] | constant | constant |
| Capture rate | 90 Hz [G1] | 72 fps (24 fps fully lit) [B2] | 60 fps [F1] | 90 Hz [U1] | 30 fps [M1] | 30 fps capture; released at 7.5 or 15 fps [G1] |
| Released frame rate | train split subsampled to 10 fps, ~10,000 frames [G1][G2]; 90 fps only in a short test segment [B2] | 72 fps (full sequences, **unverified** that nothing is subsampled) [B3] | per take, ~6 s [F1] | not released | 30 fps | 7.5 or 15 fps |
| Dynamic expressions | yes: scripted expressions, speech, conversation; ~25 min per subject [G1] | yes: 6 scripted blocks (~150 s) plus 20 s free [B2] | no: 3 or 4 held expressions [F1] | yes, ~144,000 frames per subject [U1] | yes | yes |
| Registered meshes | yes: per-frame `registration_vertices` on a template mesh, head pose, UV colour maps; only on fully-lit frames [G2][G3] | no: FLAME fits from VHAP are used in the paper but not in the download kit [B2][B3] | static Metashape reconstructions, "will be public" [F1] | tracked template mesh (internal) [U1] | yes: tracked meshes, head pose, 1024² unwrapped textures [M1] | yes [G1] |
| Light calibration | yes: `light_pattern_metadata.json`, `light_pattern_per_frame.json` [G2] | yes: 40 light positions, per-frame pattern index [B3] | **unverified** | internal | n/a | n/a |
| Resolution (released) | 2048 × 1334 AVIF q63 [G1][G2] | 3208 × 2200 AVIF [B3] | 4K [F1] | 4096 × 2668 (internal) [U1] | 2048 × 1334 [M1] | 1024 × 667 or 2048 × 1334 [G1] |
| Size | **unverified** for the head capture alone | > 1.5 TB in all, ~0.75 GB per camera-sequence zip [B3] | **unverified** | n/a | 65 TB [M1] | 4 to 32 TB [G1] |
| Licence | CC BY-NC 4.0 [G1][G4] | CC BY-NC 4.0 (download kit LICENCE) [B3]; academic, non-commercial only [B2] | **unverified** (behind registration) [F2] | not released | CC BY-NC 4.0 [M1] | CC BY-NC 4.0 [G1] |
| Access | email julietamartinez@meta.com from an institutional address [G2][G3] | Google form; on approval, a download URL and zip password [B3] | register / log in at gvv-assets.mpi-inf.mpg.de [F2] | none | public download script [M1] | public [G1] |

## Datasets

### Goliath-4 (Codec Avatar Studio, NeurIPS 2024 Datasets and Benchmarks)

- Each of the 4 subjects has 8 captures: relightable head, relightable hands, clothed full body, minimally clothed full body, and a phone version of each [G1][G2].
- **Same rig as Multiface and Ava-256.** Ava-256's "capture setup is identical to the one described in [Multiface, Cao et al.]", about 170 cameras in a 2.4 m dome [G1]. Goliath head scans "were collected from the same system as Ava-256, following the same set of actions. The main difference is that the lighting is time-multiplexed instead of constant" [G1]. Of all these datasets, it is the only one whose camera layout resembles Multiface's or Ava-256's.
- **Lighting.** Head captures run at 90 Hz. One frame in three has all ~400 lights on; the other two have a group light (one light and its four nearest neighbours) or 5 or 10 random lights [G1].
- **Splits.** The train split is subsampled to 10 fps, about 10,000 frames. The test split holds an extreme-expression segment and 30 s of conversation, with a 30 s buffer between train and test conversation frames [G1][G2]. BecomingLit's comparison table gives Goliath as "9 (90)" fps, with a footnote that 90 fps is only available for a short test segment [B2].
- **Assets per head capture** [G2]: per-camera AVIF images, part segmentation, 3D keypoints, simplified scan meshes, `kinematic_tracking/registration_vertices.zip` with mean, variance and `template_mesh.obj`, `head_pose`, `uv_image/color.zip` (per-frame unwrapped colour), `color_mean.png`, light calibration, per-view backgrounds, and a pretrained RGCA model. The released dataloader comments that registrations, keypoints, segmentation and UV colour exist "only for fully lit frames" [G3]. Geometry for partially-lit frames has to be interpolated, which is what RGCA does [R1].
- **Access.** "Access to the dataset is currently gated." Write to julietamartinez@meta.com, preferably from an institutional address [G3]. The datasheet says the same and names CC BY-NC 4.0 [G2]. Raw data (several PB) is not distributed, and the tracking and segmentation methods are internal [G2].
- **Status.** The GitHub repo was archived on 2026-01-01 (read-only; last push 2024-12-04) [G3]. Whether email requests are still answered after archiving is **unverified**. Issues on the repo from 2025 show outside users working with the head captures (for example the partially-lit-frame and light-intensity questions in issues #28 and #30) [G5].
- **Authors' own limit:** "while ava-256 supports the creation of multi-person driveable decoders and Goliath-4 supports the creation of relightable head decoders, it will likely be hard to create multi-identity relightable head decoders with our release" [G1].
- **Camera-count conflict.** The datasheet says the head dome has 172 cameras [G2], BecomingLit's table says 144 views [B2], and the RGCA and URAvatar papers say 110 cameras and 460 lights [R1][U1]. The Goliath paper says ~400 lights [G1]. How many cameras a released Goliath head capture actually has is **unverified**. Counting the `image/cam*.zip` files in a capture would settle it.
- **Frame-rate conflict.** The datasheet says "All cameras take images at 30 fps" [G2], but the paper says head images are collected at 90 fps [G1]. We take 90 Hz, which RGCA and URAvatar also state [R1][U1].

### Data behind Relightable Gaussian Codec Avatars (CVPR 2024)

- Capture: "110 cameras and 460 white LED lights at 90 Hz", 4096 × 2668, about 144,000 frames per subject. Full-on illumination every third frame for tracking; other frames lit by grouped or random sets of 5 lights [R1].
- Geometry: "topologically consistent coarse mesh tracking using multi-view full-on images". Tracked mesh, head pose, texture and gaze are interpolated to the partially lit frames. Gaussians are tied one per texel to the template mesh's UV map [R1].
- The paper evaluates 6 subjects and makes no statement about releasing data [R1]. The public route is Goliath, whose code implements RGCA and ships a pretrained RGCA head for subject AXE977 [G3][G5]. Whether RGCA's paper subjects are among Goliath's four is **unverified**.

### Data behind URAvatar (SIGGRAPH Asia 2024)

- 345 subjects (342 train, 3 eval), captured with the same 110-camera, 460-light, 90 Hz rig and the same illumination schedule as RGCA. Each subject is tracked with a template head mesh [U1].
- Phone inputs: 10 people filmed under 5 alternating illuminations [U1].
- Neither the paper nor the project page has a release statement, code or data link [U1][U2]. Not obtainable.
- Large-scale Codec Avatars (CVPR 2026, same lab) reports "emergent generalization to relightability" from post-training on unnamed "high-quality curated data". Its abstract states no data release [L1].

### BecomingLit (NeurIPS 2025)

- 10 subjects; 16 machine-vision cameras covering the frontal hemisphere; 40 LED modules spanning 180° horizontally and 60° vertically; 2200 × 3208 at 72 fps, PTP-synchronised. Every third frame is fully lit (24 fps tracking); the other frames are OLAT [B2].
- 7 sequences per subject: 6 scripted blocks (expressions, emotions, sentences; ~150 s in all) and 20 s of free expression [B2].
- Tracking in the paper: FLAME parameters from VHAP on the fully-lit frames, interpolated to the OLAT frames [B2]. The download kit's file layout has calibration, colour calibration, light patterns, per-frame light-pattern indices, AVIF images and backgrounds, but **no FLAME fits or meshes** [B3].
- Access: request form at https://forms.gle/twwZCWDahDnjFzaTA. On approval you get a download URL and a zip password. More than 1.5 TB in all, downloadable per participant, sequence or camera [B3]. Data is "shared only with approved academic institutions and only for non-commercial research" [B2]. The kit's LICENCE file is CC BY-NC 4.0 [B3].
- Camera layout: 16 cameras covering only the frontal hemisphere [B2], not a full dome like Multiface's and Ava-256's, so there are no rear views.

### FaceOLAT (3DPR, 2025)

- 139 subjects (129 train, 10 eval), 40 synchronised RED Komodo cameras at 60 fps, 4K, 331 point lights on a 2 m sphere. Each take is ~6 s with 350 lighting conditions, a fully-lit frame every 21 OLAT frames, and optical flow to correct involuntary motion [F1].
- Each subject holds 3 or 4 expressions (the paper is inconsistent on the number) [F1]. Expressions are static, so the data doesn't cover facial motion. It is useful for material priors, not for a dynamic take.
- Access: the project page links to https://gvv-assets.mpi-inf.mpg.de/FaceOLAT/, a register/log-in gate with licence terms not visible before registering [F2]. Licence and size **unverified**.

### Others checked

- **Dynamic OLAT** (Zhang et al., 2021): 36 actors, 114 LEDs, a single 4K high-speed camera at 1000 fps, giving 603,288 OLAT images at an effective 25 fps [D1]. It has only one view, so it cannot support multi-view replay. The paper says the data is made available; no download location was found (**unverified**).
- **ICT-3DRFE** and **UltraStage**: gradient illumination only (3 conditions); ICT-3DRFE has only processed data, and UltraStage is full-body [F1][B2]. Not OLAT and not dynamic heads.
- **Not relightable, for contrast:** Multiface, Ava-256, NeRSemble and RenderMe-360 all use constant illumination [G1][M1].

## What this means for the map

1. **The constraint is grounded.** A dynamic, relightable, multi-view head dataset exists, is obtainable by an academic, and comes from the same dome as Multiface. Its reference model (RGCA) stores material per texel in a template UV map and moves it with per-frame tracked geometry. That is the canonical-texture-plus-per-frame-geometry split the map describes.
2. **The data enforces the split.** In every one of these datasets the illumination changes from frame to frame (time-multiplexed). Partially-lit frames have no tracking of their own; their geometry is interpolated from neighbouring fully-lit frames [G3][R1][B2]. A model can pool those frames only if material persists over time while geometry and lighting vary per frame. Vanilla per-frame MATCH, which predicts every attribute afresh each frame, could not separate material from lighting on this data.
3. **No obtainable dataset can train feed-forward relighting across identities.** Goliath has 4 dynamic relightable subjects and BecomingLit has 10. URAvatar's 342 stay inside Meta. Realistic future relighting for this project is a per-subject fit or fine-tune on Goliath (or BecomingLit) on top of the canonical texture, not a feed-forward material predictor. The map should not let the relighting constraint push the representation toward anything more than keeping material separable.
4. **Frame-rate mismatch.** Goliath's train split is 10 fps; Multiface takes are 30 fps. Full 90 Hz exists only in a short test segment. A Goliath "take" would replay at a third of Multiface's frame rate unless the test segment is used.

## Sources

- [G1] Martinez et al., *Codec Avatar Studio: Paired Human Captures for Complete, Driveable, and Generalizable Avatars*, NeurIPS 2024 Datasets and Benchmarks. https://proceedings.neurips.cc/paper_files/paper/2024/hash/9712b78386cebdc3db7f1a48c2d20edb-Abstract.html (Sec. 2.1, 2.2, 4, Table 1, Table 2)
- [G2] Goliath-4 datasheet. https://github.com/facebookresearch/goliath/blob/main/DATASHEET.md
- [G3] Goliath repo README and `ca_code/utils/dataloader.py`. https://github.com/facebookresearch/goliath
- [G4] Goliath LICENSE (CC BY-NC 4.0). https://github.com/facebookresearch/goliath/blob/main/LICENSE
- [G5] Goliath issues #7, #20, #28, #30, and `config/rgca_example.yml`. https://github.com/facebookresearch/goliath/issues
- [R1] Saito et al., *Relightable Gaussian Codec Avatars*, CVPR 2024. https://arxiv.org/abs/2312.03704 (Sec. 3.1)
- [U1] Li et al., *URAvatar: Universal Relightable Gaussian Codec Avatars*, SIGGRAPH Asia 2024. https://arxiv.org/abs/2410.24223
- [U2] URAvatar project page. https://junxuan-li.github.io/urgca-website/
- [L1] Li et al., *Large-scale Codec Avatars*, CVPR 2026. https://arxiv.org/abs/2604.02320 (abstract only)
- [B2] Schmidt, Giebenhain, Nießner, *BecomingLit: Relightable Gaussian Avatars with Hybrid Neural Shading*, NeurIPS 2025. https://arxiv.org/abs/2506.06271 (Sec. 3, Table 1)
- [B3] BecomingLit download kit: README, LICENCE, `constants.py`. https://github.com/jonathsch/becominglit-dataset
- [F1] *3DPR: Single Image 3D Portrait Relight using Generative Priors* (FaceOLAT). https://arxiv.org/abs/2510.15846 (Sec. 3, Table 1)
- [F2] FaceOLAT project and access pages. https://vcai.mpi-inf.mpg.de/projects/3dpr/ , https://gvv-assets.mpi-inf.mpg.de/FaceOLAT/
- [M1] Multiface repo. https://github.com/facebookresearch/multiface
- [D1] Zhang et al., *Neural Video Portrait Relighting in Real-time via Consistency Modeling*, 2021. https://arxiv.org/abs/2104.00484
