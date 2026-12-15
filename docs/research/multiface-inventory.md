# Inventory of Multiface takes

Question (issue #94): what Multiface takes exist, and which of them do we have? For each subject this covers the takes, the frames per take as captured and as released, the cameras per take, and which annotations exist. It also records where the data lives and what is still to download. The evaluation-protocol decision and the canonical-appearance probe (#95) depend on it.

A **take** is one Multiface sequence: an expression (`E0xx_*` on the 40-camera rig, `EXP_*`), a gaze take (`GAZ_*`), the range-of-motion take (`EXP_ROM07_Facial_Expressions`) or a sentence (`SEN_*`).

Sources, read 2026-12-14:
- The release itself: every subject's index page (archive names and sizes), `metadata.tar` (`frame_list.txt`, `KRT`), and `audio.tar` for 7889059, 5067077, 002421669 and 002645310.
- The local `data/` folder.
- `$SCRATCH/match/data` on Hopper, read in one login-node session.
- The Multiface paper (arXiv 2207.11243 v2, HTML) and the archived repo's README and `documentation/DATASET_ASSET.md`.

`scripts/data/multiface_inventory.py` rebuilds every table here. Its per-take CSVs are in `docs/research/multiface-inventory/`:
- `release_takes.csv`: every take of the release.
- `local_takes.csv`: takes under the local `data/`.
- `hopper_takes.csv`: takes under Hopper's `$SCRATCH/match/data`.

## Summary

- **Two rigs.** 10 subjects were captured on the 40-camera rig: 34 to 40 color cameras each in `KRT`. 3 subjects (002421669, 002645310, 5067077) were captured on the 150-camera rig: 146 to 150 cameras. "40 calibrated cameras" holds only for the first group.
- **Frame rate.** Capture is 90 fps and the release is 30 fps. Frame ids step by 3 in every 40-camera take and in every sentence on both rigs. Across the 50 sentences of each of 5 subjects (2 from the 40-camera rig, 3 from the 150-camera rig), a take has 29.9 to 30.2 released frames per second of its audio, and its frame ids advance 89 to 90 per second. The paper says the same: "While the system is able to capture at 90fps, we only release data at 30fps" (Sec. 3.2). **Unresolved:** the expression and gaze takes of the 150-camera rig step by 1. Their ids run on from one take into the next, so they look like a running index, not a capture clock. They have no audio, so their frame rate is not settled.
- **Cameras.** Every take whose images are split per camera has an archive for every camera in its subject's `KRT`. The 15 cameras on disk are our subset's choice (`configs/data/multiface_subset.json`), not a limit of the release. Any held-out camera can be added by downloading it.
- **Annotations.** The release has a tracked-mesh archive for every take with images, sentences included, although the paper says sentences were not tracked (Sec. 3.4). It also has head poses, unwrapped textures and audio for the 50 sentences. It has no masks or segmentations. We made ours with Sapiens, and the TEMPEH predictions are ours too. Both cover only the 36 sentence takes of the fine-tuning subset.
- **What we have.** Hopper has the whole subset: 11 subjects, 36 sentence takes, 15 cameras each, every frame, with meshes, Sapiens masks and segmentations, and TEMPEH predictions. Locally, images are on disk for 9 of those takes (one of them with only 11 cameras). Meshes, masks, segmentations and TEMPEH predictions are on disk for all 36.

## 1. The release, per subject

Released frames are `frame_list.txt` rows. Sentence frames are min–median–max per take. "Split images" counts the takes whose images come as one archive per camera; the other takes ship all their cameras in one archive. Sizes are the release's archive sizes.

| Subject | Rig | Cameras (KRT) | Expression takes | ROM | Gaze takes | Sentences | Released frames | Sentence frames | Split images | Size (TB) |
|---|---|---|---|---|---|---|---|---|---|---|
| 002757580 | 40 | 39 | 65 | 0 | 53 | **12** | 9,791 | 64–92–118 | 65 | 1.48 |
| 002539136 | 40 | 39 | 66 | 0 | 44 | 50 | 9,903 | 64–116–172 | 49 | 1.53 |
| 6674443 | 40 | 39 | 63 | 1 | 68 | 50 | 12,381 | 75–114–155 | 51 | 1.75 |
| 6795937 | 40 | 38 | 66 | 1 | 68 | 50 | 13,478 | 84–122–168 | 58 | 2.02 |
| 8870559 | 40 | 40 | 65 | 1 | 68 | 50 | 14,914 | 97–137–202 | 59 | 2.46 |
| 2183941 | 40 | 40 | 64 | 1 | 68 | 50 | 15,115 | 75–113–159 | 46 | 2.18 |
| 002643814 | 40 | 40 | 66 | 1 | 67 | 50 | 10,258 | 62–87–135 | 36 | 1.63 |
| 5372021 | 40 | 40 | 65 | 1 | **0** | 50 | 12,619 | 113–145–179 | 54 | 2.09 |
| 7889059 | 40 | 34 | 65 | 1 | 67 | 50 | 13,541 | 80–116–157 | 47 | 1.93 |
| 002914589 | 40 | 34 | 65 | 1 | 68 | 50 | 10,179 | 64–100–136 | 4 | 1.18 |
| 5067077 | 150 | 146 | 21 | 0 | 10 | 50 | 22,928 | 72–115–196 | 81 | 11.88 |
| 002421669 | 150 | 150 | 21 | 0 | 10 | 50 | 24,375 | 78–115–160 | 81 | 13.23 |
| 002645310 | 150 | 147 | 21 | 0 | 10 | 50 | 21,399 | 37–129–197 | 80 | 8.15 |

In all, 1,934 takes and about 51 TB: images 40 TB, unwrapped textures 10 TB, and the rest tracked meshes and audio. The listings also carry 198 texture-only `*_camaverage` takes, mostly on the 150-camera rig, with no images or frame list.

- **Frames per take.** On the 40-camera rig, expressions run 10 to 202 frames (per-subject medians 46 to 98), gaze takes 1 to 162 (several are 1 or 2 frames), and the range-of-motion take 1,130 to 1,689. On the 150-camera rig, expressions run 29 to 1,542 frames and gaze takes 195 to 731. Sentences run 37 to 202 frames on both rigs (1.2 to 6.7 s at 30 fps), with per-subject medians of 87 to 145.
- **Captured frames.** At 90 fps a take holds about 3× its released frames: a take's id span plus one, e.g. 367 for 8870559's 123-frame `SEN_a_good_morrow_to_you_my_boy`. Only every third frame is released. `captured_frames_90fps` in `release_takes.csv` gives it for every take whose ids step by 3. It is blank for the 150-camera rig's expression and gaze takes, whose rate is unresolved.
- **Split versus one-archive images.** On the 40-camera rig, 357 of 462 sentences are split per camera. Most expressions (582 of 650) and gaze takes (535 of 571) come as one archive: 1.1 to 10.7 GB for an expression (median 6.7) and 0.1 to 10.7 GB for a gaze take (median 2.3). On the 150-camera rig, every take but one is split. The listing doesn't name the cameras of a one-archive take. I read the tar headers of the smallest one-archive take of each kind per subject (28 takes, `--scan-whole 1`, the `scanned_frames_per_camera` column). Each holds every camera in its subject's `KRT`, with an image for every released frame.
- **Tracked meshes.** Every take in a frame list has a `tracked_mesh` archive. In every subset take on disk, every frame has a `.bin` mesh and a `_transform.txt` head pose (`download_multiface.py`'s per-frame check, and the counts in `local_takes.csv`).
- **Audio.** `audio.tar` holds one `.wav` per sentence (50 per subject; 12 for 002757580), and none for expressions or gaze takes.

### Gaps in frame ids

27 takes skip ids beyond their step:
- On the 40-camera rig, 22 takes drop one to four frames (each step of 6 drops one, a step of 12 drops three): 17 of 002757580's, including the subset's `SEN_did_Shawn_catch_that_big_goose_without_help`, 3 of 002539136's, 1 of 8870559's and 1 of 6674443's. Another 6674443 take, `GAZ_G4_Head_movement_Partial-led_15`, skips 33 ids, 10 frames.
- 002645310 is worse. `SEN_im_going_to_search_this_house` has a 195-id gap (37 frames against 3.4 s of audio), two other sentences have a 99-id gap, and `GAZ_g010_400442_5_head_circles` has five irregular steps. `SEN_jeffs_toy_go_cart_never_worked` and `SEN_they_enjoy_it_when_I_audition` have no gap inside, but they are 0.6 to 0.8 s shorter than their audio. The README warns that "missing frames in images need to be handled for alignment".
- The subset's 002645310 sentences (`SEN_a_good_morrow_to_you_my_boy`, 98 frames; `SEN_she_always_jokes_about_too_much_garlic_in_his_food`, 197) have no gaps.

## 2. What we have

Training and evaluation runs read Hopper's copy. The local copy is for proof-of-concept and test runs on the 4090, such as the canonical-appearance probe (#95).

### Hopper: `$SCRATCH/match/data`

| Folder | Size (GiB) | Holds |
|---|---|---|
| `multiface` | 228 | The fine-tuning subset (`configs/data/multiface_subset.json`): 11 subjects, 36 sentence takes, 15 cameras each, every frame's image, tracked mesh and head pose, and `metadata` |
| `sapiens_masks/multiface` | 1.2 | Sapiens foreground masks for every image of the subset |
| `sapiens_segmentations/multiface` | 1.8 | Sapiens 1B part segmentations, the same images |
| `tempeh_predictions` | 4.8 | TEMPEH coarse meshes and UV maps for every frame of the subset (`subset_stride1`) |
| `ava-256` | 2.0 | TCE049, not Multiface |

Every one of the 36 takes has all its released frames, from all 15 cameras, with masks, segmentations and TEMPEH predictions (`hopper_takes.csv`). The subset has no audio, and no expression, gaze or range-of-motion takes. The 15 cameras are, per subject:
- the 12 that MATCH's camera-angle rule picks, which are the inputs;
- 3 at `[10, 10]`, `[-30, 15]` and `[60, 0]` (azimuth, elevation), which are the held-out cameras of the held-out subjects.

### Local: `data/`

| Folder | Subjects | Images on disk | Meshes | Notes |
|---|---|---|---|---|
| `multiface` | 8870559, 002914589 | 4 takes, 15 cameras, all frames | yes | the only local audio (8870559's 50 sentences) |
| `multiface_images_t81` | 6674443 | `SEN_however_a_boys_lively_eyes_might_rove`, 15 cameras | 4 takes | |
| `multiface_images_t81_full` | 6674443 | `SEN_take_charge_of_choosing_her_bridesmaids_gowns`, 15 cameras; `SEN_why_charge_money_for_such_garbage`, **11 cameras** | no | partial download, no `metadata` |
| `multiface_ticket84` | 5372021 | `SEN_a_good_morrow_to_you_my_boy`, 15 cameras | yes | |
| `multiface_ticket84b` | 002645310 | `SEN_a_good_morrow_to_you_my_boy`, 15 cameras | yes | |
| `multiface_meshes_t81` | the 11 subset subjects | none | all 36 subset takes | `metadata` for all 11 |
| `sapiens_masks/multiface`, `sapiens_segmentations/multiface/sapiens_1b` | 11 | | | all 36 takes, 15 cameras, every frame |
| `tempeh_predictions/multiface/subset_stride1` | 11 | | | all 36 takes, every frame |

`data/multiface/.extracted/` still has markers for all 13 subjects, but the folders of 9 subset subjects were deleted, so a rerun of `download_multiface.py` there skips archives that are gone. Delete a subject's markers before fetching it again. 5067077 and 002539136 have markers only for `metadata.tar`.

The held-out takes fully on disk locally (images from 15 cameras, meshes, masks, segmentations, TEMPEH) are:
- 8870559 `SEN_a_good_morrow_to_you_my_boy` (123 frames), the evaluation take;
- 8870559 `SEN_she_always_jokes_about_too_much_garlic_in_his_food` (162);
- 5372021 `SEN_a_good_morrow_to_you_my_boy` (138);
- 002645310 `SEN_a_good_morrow_to_you_my_boy` (98).

The canonical-appearance probe (#95) can run on any of them without a download.

## 3. What is still to download

Downloads for training and evaluation go to Hopper's `$SCRATCH/match/data`, with `scripts/data/download_multiface.py` in a CPU job array, one task per subject. Compute nodes reach the release, and such an array fetched the whole 244 GB subset in 15 minutes. The release served about 10 MB/s locally, so a large download takes hours there.

Nothing is needed for #95 on the evaluation take, which is fully on disk locally. For the evaluation protocol and training:

- **More held-out cameras.** The subset has 3 held-out cameras per subject. A 40-camera subject has 19 to 25 more in the release and a 150-camera subject about 130 more. One more camera for one sentence costs 260 to 480 MB of images (per-subject medians), so one camera across a held-out subject's 2 subset sentences is under 1 GB. All remaining cameras of the 3 held-out subjects' 6 subset sentences come to 49 GB for 8870559 and 5372021 (25 cameras each) and 78 GB for 002645310 (132 cameras).
- **Their masks and segmentations.** Each added image needs a Sapiens mask and segmentation, plus TEMPEH UV maps if the camera is also an input. No Hopper job makes these. The subset's were made on the 4090 (about 3 hours for its 76k images) and uploaded with `scripts/hopper/upload_multiface.sh`. New cameras need either the same round trip, which means downloading their images locally too, or a Sapiens job on Hopper, which needs the `sapiens_lite` environment and the Goliath segmentation checkpoint there.
- **More takes.** Only sentences are in the subset. On the 40-camera rig, most expressions and gaze takes come as one archive with all cameras inside, so they can't be fetched per camera (median 6.7 GB per expression and 2.3 GB per gaze take). The 150-camera rig's expression and gaze takes are split per camera but long (up to 1,542 frames). Their frame rate is unresolved, so check it before using one as a 30 fps take.
- **Local images, for test runs only.** Hopper has all of the subset's images. To restore a subject's deleted local images for a test run, delete its stale markers (section 2) and rerun `download_multiface.py`.

## 4. Open points

- The frame rate of the 150-camera rig's expression and gaze takes (ids step by 1, no audio).
- How a frame gap of 6 should count in temporal metrics: twice the 30 fps interval, or a cut.
- The paper says sentences were not tracked, but the release ships their tracked meshes, so nothing describes how they were tracked or how well. The map's note that "their tangential accuracy is unknown" applies to sentences in particular.
