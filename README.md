# MATCH 
Official repository for the paper

**Feed-forward Gaussian Registration for Head Avatar Creation and Editing**, ***CVPR 2026***.

<a href="https://malteprinzler.github.io/" target="_blank">Malte Prinzler</a><sup>1,2</sup>, <a href="https://www.paulogotardo.com/" target="_blank">Paulo Gotardo</a><sup>2</sup>, <a href="https://vlg.inf.ethz.ch/team/Prof-Dr-Siyu-Tang.html/" target="_blank">Siyu Tang</a><sup>1</sup>, <a href="https://sites.google.com/site/bolkartt/" target="_blank">Timo Bolkart</a><sup>2</sup>

<sup>1</sup>ETH Zürich, <sup>2</sup>  
Work partially done while Malte was an intern at Google.

<a href='http://arxiv.org/abs/2603.15811'><img src='https://img.shields.io/badge/arXiv-2603.15811-red'></a> <a href='https://malteprinzler.github.io/projects/match/'><img src='https://img.shields.io/badge/project page-MATCH-Green'></a> <a href='#citation'><img src='https://img.shields.io/badge/cite-blue'></a>

https://github.com/user-attachments/assets/d6d400f4-7d3d-4a86-ad94-2306bb2842a8


TL;DR:  Given calibrated multi-view images, MATCH infers static Gaussian splat textures in 0.5 seconds. The resulting Gaussians are in dense semantic correspondence across subjects and expressions. This allows for various applications such as editing, expression transfer, and fast avatar optimization. 

## ⚡️ Quick start guide
### 🛠️ 1. Create conda environment and install requirements

```bash
# 1. Clone repo
git clone https://github.com/malteprinzler/match/
cd match

# 2. Create conda environment for MATCH:
conda create -f environment.yaml
conda activate match

# 3. Set correct conda environment variables
conda env config vars set CUDA_HOME=<path-to-your-local-cuda12.6-installation>
conda deactivate ; conda activate match

# 4. Install requirements that need more love
pip install --no-build-isolation 'git+https://github.com/mattloper/chumpy@51d5afd92a8ded3637553be8cef41f328a1c863a'
pip install --no-build-isolation 'git+https://github.com/malteprinzler/gsplat_2dgs_sm90.git'
pip install --no-build-isolation 'git+https://github.com/malteprinzler/dqtorch.git'
pip install --no-build-isolation 'git+https://github.com/rahul-goel/fused-ssim/@031f321343102d542efc64f8161f11406d78e9d0'
GCC=gcc-9 CC=gcc-9 CXX=g++-9 pip install --no-build-isolation 'third_party/GEM/submodules/diff-gaussian-rasterization'
pip install --no-build-isolation 'third_party/GEM/submodules/simple-knn'
pip install --no-build-isolation 'git+https://github.com/facebookresearch/pytorch3d.git@75ebeeaea0908c5527e7b1e305fbc7681382db47'
pip install git+https://github.com/MarilynKeller/mesh
pip install opendr==0.78 --no-build-isolation
cd third_party/TEMPEH/modules/liegroups && python setup.py install && cd -
pip install kaolin==0.18.0 -f https://nvidia-kaolin.s3.us-east-2.amazonaws.com/torch-2.7.1_cu126.html
pip install third_party/pyrender
cd third_party/GEM/styleunet/stylegan2_ops/; python setup.py install ; cd -
pip install 'git+https://github.com/MarilynKeller/mesh@e8b04be3aaa1d262a3b7a05ef9e4085b4836b049'
pip install 'mediapipe>=0.10.30' 'protobuf>=5.28,<6'
pip install numpy==2.2.6


# 5. register match as package
pip install -e match


```

### 📥 2. Download assets
Download the assets from https://drive.google.com/drive/folders/1Lq5gvGe6MHHlfSSafKmrieztskAc3-bB?usp=sharing and unzip them under `./assets/`


### 🎬 3. Download example data from Ava256
run `condor/run.py configs/data/download_ava256_quickstart.gin`
this will download a small subset of the Ava-256 dataset to `data/ava-256`

### 🌐 4. Infer coarse mesh
run `condor/run.py configs/tempeh/save_predictions_quickstart.yml`
this will save the coarse mesh and uv renderings to `data/tempeh_predictions/ava-256/quickstart`

### 🚀 5. Inferring MATCH
run `condor/run.py configs/match/save_camera_sweeps_quickstart.gin`
this will infer MATCH and save the results to `experiments/match/quickstart`


## Running MATCH on your own calibrated capture
The `calibrated` dataset type runs both inference stages (TEMPEH coarse mesh, then MATCH camera sweeps) on a synchronized multi-view capture with an OpenCV calibration. It needs no Ava-256 data, no head tracking and no kinematic or FLAME fits. A one-frame run on a real 12-camera capture is in [Calibrated-capture smoke test](#calibrated-capture-smoke-test).

### Capture folder
One capture folder is one subject and one sequence. Folder names may contain spaces.
```
<capture>/
  images/frame{FFFFFF}_cam{CCC}.png   # e.g. frame000000_cam011.png; 8-bit sRGB, alpha is dropped
  opencv_ba.txt                       # the calibration, the single source of truth
```
- Frames and cameras come from the image names. The camera ID is the integer in `cam{CCC}`, and camera `N` is the `N`-th camera line of `opencv_ba.txt`.
- If a frame is missing a camera's image (or mask), the dataset logs a warning and skips that frame/camera pair. With 12 cameras and the 12 pretrained camera angles, that skips the whole frame.
- `opencv_ba.txt` has `#` comment lines and one line of 19 values per camera:
  `fu u0 v0 ar s  k1 k2 p1 p2 k3  qw qx qy qz  tx ty tz  width height`
  - Intrinsics: `K = [[fu, s, u0], [0, fu*ar, v0], [0, 0, 1]]`, OpenCV pixel convention. Nonzero skew `s` raises an error.
  - Distortion: OpenCV's 5-coefficient model. The dataset undistorts images and masks at load time with `K` kept as is, so both models see pinhole cameras.
  - After undistorting, the dataset cuts each image and mask to Ava-256's aspect ratio (width/height 0.651), centered on the head where the image allows: 1024×1024 becomes 667×1024. Both models then use their Ava image sizes.
  - Extrinsics: the quaternion (scalar first) and `t` give `[R | t]`, which maps **world to camera**.
  - Units: the translation is in mm. `scale_factor` (default `1/1000`) converts to meters.
  - `width height` is the native image size. All cameras of a capture must share it.
- The dataset puts the head at the world origin. By default the head center is the point closest to all optical axes. On `background 1` that is (−17, 4, 966) mm, which projects near the mouth and chin. You can override it with `scene_center` (calibration units). `scene_rotation` (3×3, default identity) sets the world axes to MATCH's convention: x toward the subject's left, y down, z toward the back of the head. Identity is right when the calibration's world frame is a roughly front-facing camera (x right, y down, z forward).
- A folder that holds several capture folders (each with its own `opencv_ba.txt`) also works as the root. Subject and sequence IDs default to the capture folder name; set `subject_id` / `sequence_id` to override them (only when the root holds a single capture; with several, the overrides raise an error).

### Mask folder
Both stages need foreground masks: TEMPEH multiplies its input images by them, and MATCH whitens the background with them. The mask folder is separate from the capture folder and holds one mask per image, **with the same file name** (`frame{FFFFFF}_cam{CCC}.png`), in raw (distorted) image space at the native size. Masks may be binary or soft (0–255), single-channel or RGB (the first channel is used). For a root with several captures, use `<mask folder>/<capture folder name>/<image name>`.

Until real masks exist, make interim masks with Sapiens (everything that is not `Background` is foreground). This needs the `sapiens_lite` environment (`source scripts/sapiens/install_environment.sh`) and the bfloat16 Sapiens 1B Goliath segmentation checkpoint at `assets/sapiens/checkpoints/bfloat16/seg/checkpoints/sapiens_1b/` (or pass `--checkpoint`):
```bash
conda activate sapiens_lite
python scripts/sapiens/capture_masks.py "data/captures/background 1" "data/captures/masks_sapiens/background 1" \
  --contact-sheet-frame 0
```
Check `<mask folder>/contact_sheets/frame000000.png` before running the models: hair against foliage and a white shirt against the sky are the usual failure cases.

**Switching to real masks** changes one path in each config (`mask_dir` for TEMPEH, `CAPTURE_MASK_DIR` for MATCH). Because both stages read the masks, **re-run TEMPEH, then MATCH** after the swap. MATCH reads TEMPEH's coarse mesh and UV maps, so running MATCH alone would mix old TEMPEH outputs with new masks.

### Configs
| stage | config | edit |
|---|---|---|
| TEMPEH | `configs/tempeh/save_predictions_calibrated.yml` | `data_dir` (capture folder), `mask_dir`, `out_dir`, `nframes` (`-1` = all), `frame_stride` |
| MATCH | `configs/match/save_camera_sweeps_calibrated.gin` | `CAPTURE_ROOT`, `CAPTURE_MASK_DIR`, `CAPTURE_TEMPEH_DIR` (= TEMPEH's `out_dir` + `/calibrated`), `OUT_DIR`, `NFRAMES`, `CAPTURE_FRAME_STRIDE` |

Use the same capture, masks, frame count and stride in both configs. Run them in order:
```bash
PYTHONPATH=$(pwd) python condor/run.py configs/tempeh/save_predictions_calibrated.yml
PYOPENGL_PLATFORM=egl PYTHONPATH=$(pwd) python condor/run.py configs/match/save_camera_sweeps_calibrated.gin
```
- TEMPEH writes `<out_dir>/calibrated/<subject>/<sequence>/<frame>/{verts.npy, uv_cam<ID>.png, vis.jpg}`. `verts.npy` is in the calibration's frame and units. The UV maps are rendered in the (Ava-aspect) image, as for Ava.
- MATCH writes `<OUT_DIR>/<frame>_input.jpg` (input grid), `<frame>_pred.jpg` (renders of the input views) and `<frame>_sweep.mp4`. As for Ava and NeRSemble, an input view whose UV map is missing gets zeros; the dataset logs a warning for each such view.
- Keep the gin config's path free of spaces: `condor/run.py` does not quote it. Paths inside the configs may contain spaces.

Optional values, not in the shipped configs. Add them to the TEMPEH `--datasets` dict and to the MATCH `dataset_kwargs`:
- `scene_center: [x, y, z]` in calibration units, if the optical-axes estimate is off.
- `scene_rotation: [[...], [...], [...]]`, if the calibration's world frame is not front-facing.
- `subject_id`, `sequence_id`, `scale_factor`.

Framing uses the Ava quickstart's sizes on the Ava-aspect images: TEMPEH's 256×167 input with no head crop and 786×512 UV maps; MATCH's 786×512 image (`CAPTURE_HEIGHT/WIDTH`) and the pretrained 640×512 head crop. For 1024×1024 images, a focal length of about 2400 px and the head about 1 m from the cameras, this makes the head about as large as in Ava. For a rig where the head is much larger or smaller in the image, change the image sizes.
- `CAPTURE_HEAD_CROP_OFFSET_Y = -128` instead of the pretrained −64: on `background 1` with −64, the hair reaches the top edge of the crop in the cameras that look up from below. The crop clamps to the image instead of padding, so a larger offset changes nothing once it reaches the top edge.
- The resize must keep the aspect ratio of the cut images (the dataset raises an error otherwise).

### Debug CLI
Load one sample on the CPU and save a figure of every view: the resized image with the head-crop box and the projected head center, the crop with its mask, and the mask alone. It also logs the camera-to-slot assignment. Its defaults match the MATCH config's framing.
```bash
PYTHONPATH=$(pwd) python match/data/calibrated_capture_dataset_cli.py \
  --root "data/captures/background 1" --mask-dir "data/captures/masks_sapiens/background 1" \
  --out demos/calibrated_sample.png
```
Other options: `--index`, `--height/--width`, `--crop-height/--crop-width/--crop-offset-y/--crop-offset-x`, `--no-crop`, `--scene-center X Y Z`, `--all-cameras` (every camera instead of the 12 pretrained camera-angle slots).

### Opt-in real-capture test
`tests/test_real_capture.py` loads one sample of a real capture with the MATCH config's framing. It checks that all 12 cameras are present with the right shapes and that the head center projects onto the foreground mask in every view. It is skipped unless both variables are set:
```bash
MATCH_REAL_CAPTURE="data/captures/background 1" MATCH_REAL_CAPTURE_MASKS="data/captures/masks_sapiens/background 1" \
  PYTHONPATH=$(pwd) python -m pytest tests/test_real_capture.py
```


## Driving a pretrained MATCH-based GEM avatar with a monocular video
- download the example data from https://drive.google.com/drive/folders/1lbT4Rph91dKs2St0VpJWlNKSqNOthFDe?usp=sharing and place it under `./example_data`
- run `condor/run.py configs/GEM/cross_eval_APP152.yml`. This will create the reenacted videos under `experiments/GEM/avatars/UNION_FINAL_APP152/FINAL_regressor_pcacomponents150/val_predictions`


## Creating a MATCH-based GEM avatar from multi-view videos
We demonstrate how a set of registered Gaussian splat textures of a person predicted by MATCH can be leveraged to create lightweight animatable head avatars. 

- Download the example data by running `condor/run.py configs/data/download_ava256_GEM.gin`
- Infer the coarse mesh initialization on the data: `condor/run.py configs/tempeh/save_predictions_GEM.yml`
- If you haven't done so yet, create a separate `sapiens_lite` conda environment by running `source scripts/sapiens/install_environment.sh`.
- activate the `sapiens_lite` environment
- create the sapiens segmentation masks by running `scripts/sapiens/seg_ava256.sh data/ava-256 data/sapiens_segmentations/ava-256/framestride_1 1 "APP152 PGO261"`
- MATCH prediction: To predict textures of Gaussian splats for a particular subject that can then be converted into an animatable avatar, please run `condor/run.py configs/match/save_GEM_dataset.gin`. By default, this will store the results under `experiments/match/GEM_datasets`
- Then run `condor/run.py configs/GEM/combine_GEM_datasets.gin`. This creates meta-data to combine the predictions on different sequences into one dataset which is stored under `match/GEM_datasets/<subject_id>/UNION_GEM_<subject_id>`.

- Fit FLAME against registrations: `condor/run.py configs/GEM/fit_flame_APP152.yml`

- Compute PCA over the registered Gaussians: `condor/run.py configs/GEM/pca_gauss_APP152.yml`

- Predict expression features for monocular driving for both target and driving subjects: 
    `condor/run.py configs/GEM/predict_face_features_APP152.yml`
    `condor/run.py configs/GEM/predict_face_features_PGO261.yml`

- Launch coefficient regressor training: `condor/run.py configs/GEM/train_avatar_APP152.yml`



## Evaluating pretrained MATCH on a sequence
`scripts/match/eval_sequence.py` runs the pretrained model on every frame of one Ava-256 segment (one forward pass per frame, the 12 standard input cameras) and renders it from held-out cameras that are never inputs. `configs/match/eval_sequence_SEN_a_good_morrow.gin` evaluates the 40 frames of TCE049's `SEN_a_good_morrow_to_you_my_boy` with 3 held-out cameras. It writes a 24 fps grid video (prediction and real image from the held-out camera closest to frontal, the TEMPEH coarse mesh and an orbit around the head), a preview with each source frame shown once, `metrics.json` (masked PSNR/SSIM/LPIPS per frame and held-out camera, plus raw flicker and flow-aligned error per frame pair), per-frame plots and copies of the configs.

- Run the quickstart steps 1 to 4 first, then download the held-out cameras and infer TEMPEH meshes for every frame of the segment. The commands are in steps 1 and 2 of the config's header.
- Smoke check (3 frames, 1 held-out camera, ~3 min). Output goes to `experiments/match/eval_sequence/smoketest`:
    ```bash
    PYTHONPATH=$(pwd) PYOPENGL_PLATFORM=egl torchrun --standalone --nnodes=1 --nproc-per-node=1 \
      scripts/match/eval_sequence.py --gin_configs configs/match/eval_sequence_smoketest.gin
    ```
- Full run (~27 min). Use the same command with `configs/match/eval_sequence_SEN_a_good_morrow.gin`; output goes to `experiments/match/eval_sequence/SEN_a_good_morrow`. It uses the whole 24GB GPU, so nothing else may hold GPU memory. Leave `PYTORCH_CUDA_ALLOC_CONF` unset.
- Check the outputs: `python -m pytest tests/test_eval_sequence_outputs.py tests/test_eval_sequence_smoketest.py`.
- Correspondence error. `metrics.json`'s `correspondence_error` section holds the distance in mm between each texel's predicted position and the registered-mesh position of its spot, per frame, averaged over skin, eyes, mouth and ears. It needs the capture's registered meshes (`kinematic_tracking/registration_vertices.zip`, ~440 MB for TCE049, not on disk by default). Without them the section is a note that names the missing file. To download them: `python scripts/data/download_ava256.py -o data/ava-256 --captures-file assets/ava256/1_id.csv --assets kinematic_tracking -s 4TB`.
- Texture filter (per-frame MATCH only). Binding `TEXTURE_FILTER_SIGMA = <frames>` smooths each texel's Gaussian parameters over frames with a centred Gaussian of that width (`match/sequence_eval/texture_filter.py`); `metrics.json` records it in a `texture_filter` section. To compare runs, `python -m match.sequence_eval.table <run folders>` prints one Markdown row per run, and `python -m match.sequence_eval.flicker_lpips --out <prefix> <run folders>` writes the flicker-against-LPIPS points of a sweep over sigma (`<prefix>.json`, with the mean over sequences) and their plot (`<prefix>.png`).
- `background 1` with temporal MATCH (flicker-only, sliding windows). This runs all 30 frames of the `background 1` capture through temporal MATCH at initialization, i.e. the pretrained checkpoint with no-op temporal sublayers, in sliding windows of 4 frames. Every camera is an input, so there are no held-out cameras: the fixed view is input camera 0, and `metrics.json` has flicker and jitter scores but no PSNR/SSIM/LPIPS (its `quality_scores` entry says they were not computed and why). Its `inference` section records each frame's window start and slot. First make the masks and the TEMPEH predictions for all 30 frames (steps 1 and 2 in the header of `configs/match/eval_sequence_background1_flicker.gin`). Output goes to `experiments/match/eval_sequence/background1_temporal`:
    ```bash
    PYTHONPATH=$(pwd) PYOPENGL_PLATFORM=egl torchrun --standalone --nnodes=1 --nproc-per-node=1 \
      scripts/match/eval_sequence.py --gin_configs configs/match/eval_sequence_background1_temporal.gin
    ```
    For per-frame MATCH, use `configs/match/eval_sequence_background1_flicker.gin` instead (output in `experiments/match/eval_sequence/background1_flicker`). Check both runs with `python -m pytest tests/test_eval_sequence_outputs.py tests/test_eval_sequence_temporal_outputs.py`.

## Training TEMPEH
- Download the entire ava-256 dataset using `condor/run.py configs/data/download_ava256_full.gin`
- Start tempeh training by running `condor/run.py configs/tempeh/train_tempeh.yaml`

## Training MATCH
Coming soon...

Gradient clipping now applies to every training run, per-frame MATCH included. Before, the runner clipped the gradient norm over a parameter iterator the optimizer had already used up, so training silently never clipped. It now clips to `max_grad_norm` (default 1.0) over the trainable parameters, so per-frame runs, resumed pretrained runs too, can train differently than before.

### Single-GPU smoke test
`configs/match/train_match_smoketest.gin` runs 50 training steps (with evals at steps 25 and 50) on the quickstart data to check that the training loop works. It is not a real training run. It was tested on a single RTX 4090 (24GB) under WSL2, peaking at ~17GB of GPU memory.

- Run the quickstart steps 3 and 4 first. The smoke test only needs the single frame with TEMPEH predictions under `data/tempeh_predictions/ava-256/quickstart`; Sapiens segmentations and kinematic tracking are not required.
- Run the smoke test:
    ```bash
    PYOPENGL_PLATFORM=egl PYTHONPATH=$(pwd) PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
      torchrun --standalone --nnodes=1 --nproc-per-node=1 scripts/match/train_match.py \
      --gin_configs configs/match/train_match_smoketest.gin
    ```
    Results are written to `experiments/clean/match_smoketest`.

To fit in 24GB, the config uses 4 input views and a 32x32 grid of UV patches (`uv_patch_size = 16` at `uv_res = 512`). The image-UV patch correspondence step scales with input views x UV patches x pixels, and the full 12-view setup does not fit.

#### Troubleshooting (WSL2)
- `EGL_NOT_INITIALIZED` / `failed to open /dev/dri/renderD128: Permission denied`: the render device is owned by a group your user is not in. Check with `ls -ln /dev/dri`, then either run `sudo chmod 666 /dev/dri/renderD128` (resets when WSL restarts) or add yourself to the owning group permanently, e.g. for gid 992: `sudo groupadd -g 992 render992 && sudo usermod -aG render992 $USER`, followed by `wsl --shutdown`.
- `pyglet.gl.ContextException: Could not create GL context` during evaluation: `PYOPENGL_PLATFORM=egl` is not set.
- `XStartError: Xvfb program closed ... server already running`: an Xvfb from a crashed run still holds display `:99`. Kill it with `pkill -f "[X]vfb -br.*:99"`.

### Temporal MATCH clip-training smoke test
`configs/match/train_temporal_match_smoketest.gin` runs 4 clip steps of temporal MATCH, then one validation pass and one checkpoint, to check that clip training works. It uses the default temporal training config, `configs/match/train_temporal_match.gin` (the pretrained uv_res_1024 weights, clips of 4 frames, 12 input and 12 render views, gradient checkpointing, spatial weights and Sapiens frozen), with different data. It is not a real training run.

- No Ava-256 training subject is on disk, so the smoke test trains on the held-out subject TCE049: its `SEN_a_good_morrow_to_you_my_boy` segment, the only one with TEMPEH predictions at every frame. Create them first with [Evaluating pretrained MATCH on a sequence](#evaluating-pretrained-match-on-a-sequence), step 2. The default config never trains on held-out subjects.
- Run the smoke test:
    ```bash
    PYOPENGL_PLATFORM=egl PYTHONPATH=$(pwd) PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
      torchrun --standalone --nnodes=1 --nproc-per-node=1 scripts/match/train_match.py \
      --gin_configs configs/match/train_temporal_match_smoketest.gin
    ```
    Results are written to `experiments/match/temporal_match_smoketest`. Delete that folder before rerunning: a run resumes its own checkpoints.

On a single RTX 4090 (24GB) under WSL2, one step on a clip of 4 frames x 12 views takes ~8.3 s and peaks at 16.9 GiB of allocated GPU memory (`torch.cuda.max_memory_allocated`, logged per step as `Resources/GPU/peak_allocated(GB)`), with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`. Without that setting the caching allocator reserves ~24.9 GiB, more than the card has, and a step takes ~10.2 s. The first step takes ~20 s. The whole smoke test takes a few minutes.

The step fits because, with gradient checkpointing, the frames of a clip share only the temporal sublayers: each block's spatial part, the rendering and the losses are recomputed for backward one frame at a time, LPIPS one image at a time, and the frozen correspondence search and Sapiens encoder run frame by frame. None of this changes what is computed. Under WSL2, a run that needs more than 24GB does not fail with an out-of-memory error. The driver moves the excess into system memory and the run gets 5-10x slower, so check the logged peak, not just that the run finishes.

### Temporal trajectory loss
The option `temporal_loss_weight` (default 0, off) adds a loss on each texel's trajectory over a clip of 3 or more frames: the mean over texels and frame triples of the squared second difference `|x[t+1] - 2 x[t] + x[t-1]|^2` of the texel's final position in mm (TEMPEH part plus offset), plus `temporal_loss_rgb_weight` times the same for its colour. It is added once per clip. Texels are weighted by `geometry_loss_weights_by_part`. Training logs the unweighted terms as `training/temporal_xyz_loss` and `training/temporal_rgb_loss`.

Two configs train with it, both with `temporal_loss_weight = 1e-3` and `temporal_loss_rgb_weight = 1000` from `configs/match/temporal_loss.gin`. These follow MATCH's loss convention (squared-mm geometry terms at 1e-3, colour terms at ~1), so the position term is weighted 1e-3 and the colour term 1; balancing the two at initialization is follow-up #44.
- `configs/match/train_temporal_match_temporal_loss.gin`: temporal MATCH, i.e. `configs/match/train_temporal_match.gin` plus the loss.
- `configs/match/train_match_clips_temporal_loss.gin`: per-frame MATCH trained on clips, with no temporal sublayers. Only the offset head trains (`train_offset_head_only`: the output layers that predict each texel's offset and attributes, 1.8M parameters against the temporal cells' 12.6M), at a learning rate of 4e-6 (`configs/match/per_frame_match_on_clips.gin`). Every other weight stays frozen, as in the temporal cells.

Each one has a `_smoketest.gin` version that runs on the data of the temporal clip-training smoke test above. The command is the same as above, with a different `--gin_configs`. Results go to `experiments/match/<NAME>`. `train_match.py` applies `--gin_bindings` after the configs, so a weight sweep needs no new config file, e.g. `--gin_bindings "Options.temporal_loss_weight = 1e-2" --gin_bindings "NAME = 'temporal_match_temporal_loss_1e-2'"` (a new `NAME` per run, since a run resumes the checkpoints in its folder). On TCE049 the pretrained model's `temporal_xyz_loss` is 10-30 mm² and its `temporal_rgb_loss` 0.07-0.12 per clip, so the loss adds 0.08-0.15 to a clip loss of ~0.77, 70-90% of it from colour. A temporal MATCH step takes ~8.4 s and peaks at 14.7 GiB allocated. A per-frame-on-clips step, which trains only the offset head, takes ~5.3 s and peaks at 12.9 GiB.

### Image-token temporal attention (ablation)
Temporal MATCH puts temporal attention on UV tokens only. The option `temporal_image_tokens` (default off, needs `temporal`) also gives every block a temporal sublayer over image tokens: one sequence of T frames per (camera, image patch position), with the same norm, zero-initialized output projection and frame embedding as the UV-token sublayer. At initialization the model is still per-frame MATCH. `configs/match/train_temporal_match_image_tokens.gin` is `configs/match/train_temporal_match.gin` with only this switch on (and its own output folder). `configs/match/train_temporal_match_image_tokens_smoketest.gin` is the matching smoke test, run with the command above.

A 12-view frame has 61,440 image tokens against 4,096 UV tokens. To keep the step on a 24GB card, the temporal sublayers run 4,096 token positions at a time, and a block with an image-token sublayer is checkpointed as a whole on top of the per-frame checkpoints described above. Neither changes what is computed. A step on a clip of 4 frames x 12 views then takes ~11.2 s and peaks at 17.1 GiB allocated, against ~8.4 s and 16.9 GiB without the switch (with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`; reserved ~20.6 GiB, ~22.3 GiB in use on the card). With `expandable_segments` the driver cannot spill into system memory, so running out of memory fails with `CUDA driver error: out of memory` instead of slowing down.

### Calibrated-capture smoke test
A one-frame inference run on a real capture: interim masks, TEMPEH, then MATCH camera sweeps. It checks that the whole [calibrated-capture pipeline](#running-match-on-your-own-calibrated-capture) works on real data; it says little about output quality. It was run on frame 0 of `background 1` (12 cameras, 1024×1024, outdoor) on a single RTX 4090 under WSL2, with the shipped configs and only the paths changed.

1. Masks (skip if you have real ones). In the `sapiens_lite` env, `python scripts/sapiens/capture_masks.py "<capture>" "<mask folder>" --contact-sheet-frame 0`. For one frame this took 24 s.
2. TEMPEH. Set `data_dir`, `mask_dir`, `out_dir` in `configs/tempeh/save_predictions_calibrated.yml` (`nframes: 1`), then:
    ```bash
    PYTHONPATH=$(pwd) python condor/run.py configs/tempeh/save_predictions_calibrated.yml
    ```
    Expect `verts.npy`, `vis.jpg` and 12 files `uv_cam0.png` … `uv_cam11.png` (786×512, framed like the dataset's 667×1024 images) in `<out_dir>/calibrated/background 1/background 1/000000/`. The run took 20 s. On `background 1`:
    - The coarse mesh, shifted by the head center and scaled to meters, has a bounding box of 0.20 × 0.34 × 0.24 m centered within 12 mm of the origin. The 0.34 m height includes the neck; Ava-256's quickstart mesh is 0.22 × 0.33 × 0.27 m.
    - 98–99% of each UV map's covered pixels fall inside the Sapiens foreground mask (undistorted and cut like the images).
3. MATCH. Set `CAPTURE_ROOT`, `CAPTURE_MASK_DIR`, `CAPTURE_TEMPEH_DIR` (TEMPEH's `out_dir` + `/calibrated`) and `OUT_DIR` in `configs/match/save_camera_sweeps_calibrated.gin`, then:
    ```bash
    PYOPENGL_PLATFORM=egl PYTHONPATH=$(pwd) python condor/run.py configs/match/save_camera_sweeps_calibrated.gin
    ```
    Expect `000000_input.jpg`, `000000_pred.jpg` and `000000_sweep.mp4` in `OUT_DIR`, with a single pass over the dataset (`Dataset [calibrated_val]: 1/1`) and no skipped frames or zero-filled UV maps. The run took 96 s end to end, 41 s of it on the one sample (200-frame sweep render included). On `background 1` the renders show the whole head in all 12 views, with a slightly cool color cast and a dark, noisy shirt and foliage at the bottom of the crop.

When the dataset is built (MATCH run, debug CLI), it logs which camera fills each of the pretrained model's 12 camera-angle slots and how far off it is. For `background 1`:
```
INFO:match.data.calibrated_capture_dataset:/path/to/background 1: camera-angle slot assignment
  camera 0 -> slot 0 [az 0, el 0], angular error 1.1 deg
  camera 9 -> slot 1 [az 0, el -15], angular error 2.9 deg
  camera 1 -> slot 2 [az 20, el 0], angular error 0.6 deg
  camera 7 -> slot 3 [az 20, el 36], angular error 25.2 deg
  camera 4 -> slot 4 [az 20, el -15], angular error 14.3 deg
  camera 2 -> slot 5 [az -20, el 0], angular error 3.1 deg
  camera 8 -> slot 6 [az -20, el 36], angular error 32.3 deg
  camera 6 -> slot 7 [az -20, el -15], angular error 6.2 deg
  camera 3 -> slot 8 [az 40, el -5], angular error 11.9 deg
  camera 10 -> slot 9 [az 40, el 25], angular error 59.8 deg
  camera 5 -> slot 10 [az -40, el -5], angular error 14.9 deg
  camera 11 -> slot 11 [az -40, el 25], angular error 68.5 deg
```
This rig is a horizontal arc (azimuth −26° to +33°) plus a vertical column at azimuth ≈ 0° (elevation +18° to −30°). The training rigs have upper side cameras at +25° to +36° elevation, and this rig has nothing there. So the four upper slots (3, 6, 9, 11) go to cameras 25–69° away. Slots are filled in order, each taking the nearest camera still unused, so the last slots get what is left. Expect this to lower quality, mostly on the top of the head and the forehead. It does not break the run. TEMPEH builds the same dataset but does not print the log, as `save_predictions.py` does not configure logging.

The masks in this run covered frame 0 only. That is fine for TEMPEH and MATCH with `nframes: 1`. The debug CLI loads every frame, so with those masks it logs a "missing mask" warning for each of frames 1–29.
<!-- - Make sure you downloaded the entire ava-256 dataset as described [here](#training-tempeh).
- Download the NeRSemble dataset following the instructions from the [official repository](https://github.com/tobias-kirschstein/nersemble-data). For all further steps, we assume that the nersemble dataset root is `data/nersemble/`
-  -->



<!-- 
### Data preprocessing
#### Sapiens segmentation: 
We require sapiens segmentation masks for training. 
- Please follow the instructions <a href='https://github.com/facebookresearch/sapiens/blob/main/lite/README.md#-installation'>here</a> to set up the `sapiens_lite` conda environment.
- Download the pretrained segmentation weights for the bfloat16 version of the `sapiens-seg-1b` model from <a href='https://huggingface.co/facebook/sapiens'>here</a> and place it under `assets/sapiens/checkpoints/bfloat16/seg/checkpoints/sapiens_1b/sapiens_1b_goliath_best_goliath_mIoU_7994_epoch_151_bfloat16.pt2`
- edit `configs/sapiens/segment_ava256.gin` according to your needs
- run `condor/run.py configs/sapiens/segment_ava256.gin` which will start the semantic segmentation.  -->

## Multiface
`scripts/data/download_multiface.py` fetches part of the [Multiface](https://github.com/facebookresearch/multiface) release into `data/multiface`. It selects by subject (`--subjects`), whole sequence name (`--sequences`), asset (`--assets metadata audio image mesh texture`) and camera (`--cameras`, which narrows only the sequences whose images and textures the release splits per camera), or takes all of these from a subset file (`--subset`). `--dry-run` lists the selected archives and their sizes. Archives are checked against the release's md5 checksums, and a rerun skips archives it already extracted. The script fetches nothing if the selection would leave less than `--min-free-gb` (default 100) free. After fetching, it checks that every frame of every selected sequence has its tracked mesh, head pose and an image from each selected camera, and that KRT calibrates every selected camera. It stops with `IncompleteSubset` if anything is missing.

### Fine-tuning subset
`configs/data/multiface_subset.json` is the subset for the temporal fine-tune and its evaluation (#68). To fetch it:
```bash
condor/run.py configs/data/download_multiface_subset.gin   # or: python scripts/data/download_multiface.py --subset configs/data/multiface_subset.json
```
The subset is 244 GB: metadata (`KRT` calibration, `frame_list.txt`), tracked meshes with head poses (`tracked_mesh/<sequence>/<frame>.bin` and `<frame>_transform.txt`), and images (`images/<sequence>/<camera>/<frame>.png`). The release served it at about 10 MB/s in 2026-12, about 7 hours, and parallel downloads did not go faster. It holds:
- **Subjects.** 8 training subjects (`002914589`, `6795937`, `6674443`, `2183941`, `002643814`, `7889059`, `002757580`, `002421669`) and 3 held-out subjects (`8870559`, `5372021`, `002645310`), listed in `heldout_subjects`. `002914589` (2 sentences, 10 GB) is the smallest training subject, for the local smoke run. `5067077` and `002539136` are left out because their world frames are rotated away from the face (`excluded_subjects`).
- **Sequences.** Speech sentences (`SEN_*`) only, 96-168 frames (3-6 s at 30 fps) each. Training subjects have up to 4 sentences. Each held-out subject has the evaluation sentence `SEN_a_good_morrow_to_you_my_boy` and the validation sentence `SEN_she_always_jokes_about_too_much_garlic_in_his_food`, and no training subject has either script. The evaluation sequence is `8870559` / `SEN_a_good_morrow_to_you_my_boy` (`evaluation`).
- **Cameras.** 15 per subject: the 12 that MATCH's camera-angle rule picks for `AVA_CAMERA_ANGLES`, in that order, then 3 for `extra_camera_angles` (`[10, 10]`, `[-30, 15]`, `[60, 0]`). The 3 extra cameras are the held-out cameras of the evaluation and spare render targets for training subjects. Camera directions are taken in Multiface's world frame, which is oriented like Ava-256's, from the subject's median head position (`head_center_mm`). `camera_angles` gives each camera's azimuth and elevation.
- The release has no foreground masks. They come from Sapiens; see [Masks and segmentations](#masks-and-segmentations).

The `multiface` dataset's training split drops the held-out subjects and its validation split keeps only them. It reads them from `assets/multiface/validation_ids.json`, which is not in git. To write it from `heldout_subjects`:
```bash
python scripts/data/write_multiface_validation_ids.py
```

Only the subjects, sequences and cameras listed in the subset file are on disk. A dataset should take its cameras and sequences from this file, not from `KRT` or `frame_list.txt`, which list all of them.

The same command works on Hopper. Run it on the login node or in a CPU job, with `--dest` under `$SCRATCH`, since compute nodes may have no internet. Extracted files get the current time as their modification time, so the 90-day scratch purge counts from the download, not from the release's 2019-2021 dates.

### Masks and segmentations
The release has no foreground masks, so they come from Sapiens, together with the part segmentations that MATCH's `noloss_masks` read. `scripts/sapiens/segment_multiface.py` runs the Sapiens 1B Goliath segmentation checkpoint once per image of the subset, with the model, the 28 labels (`assets/sapiens/segmentation_labels.json`) and the preprocessing of Ava-256's segmentations: gamma 2.2 on the linear PNGs, a squash to 1024x768 (Multiface's images have Ava-256's aspect ratio), and the logits upsampled to the raw image size before the argmax. Each image is first zoomed out to Ava-256's focal length about its camera's principal point, as the `multiface` dataset zooms it, and the labels are mapped back to the raw image. Without the zoom, Multiface's longer lenses frame the head 1.5x larger than Ava-256's, and Sapiens labels patches of face (up to a fifth of it) as arms, legs and shoes, which `noloss_masks` would drop from the image losses. From each image's class map it writes two single-channel PNGs at the raw size, in the image tree's layout:
- `data/sapiens_segmentations/multiface/sapiens_1b/<capture folder>/<sequence>/<camera>/<frame>.png`: the class index per pixel. Pass the root as the dataset's `sapiens_segmentation_directory`.
- `data/sapiens_masks/multiface/<capture folder>/<sequence>/<camera>/<frame>.png`: 255 where the class is not `Background`, else 0. Pass the root as `mask_directory` (and as TEMPEH's `mask_dir`).

It needs the `sapiens_lite` environment and the checkpoint described under [Mask folder](#mask-folder). To run it on the whole subset:
```bash
condor/run.py configs/sapiens/segment_multiface.gin   # or the command at the top of scripts/sapiens/segment_multiface.py
```
It takes about 3 hours for the subset's 76k images on an RTX 4090. A subject is processed only once all its selected images are on disk, so subjects still downloading are skipped and reported. Images that already have both outputs are skipped, so the same command finishes the remaining subjects after the download, or resumes after an interruption. `--subjects` limits the run to some subjects. For each finished subject it writes two contact sheets of one frame across the subject's cameras, `contact_sheets/<capture folder>.png` under each output root: check the mask overlay for hair and the shoulders, and the part labels for hands and clothing.

The masks take in some of Multiface's near-black studio background: between hair strands, along the hair outline and beside the neck. MATCH renders no Gaussians there, so each such pixel would cost nearly the full error in the image losses and the image metrics. The `multiface` dataset therefore finds dark patches inside each mask that are wider than the gaps between hair strands and join the background outside the mask (`studio_background` in `match/data/multiface_dataset.py`, #76). It sets them to 0 in `mask` and labels them `Torso` in `sg_parts`, the same as the padding of its zoom. The image losses skip them through `noloss_masks`, and the sequence evaluation's image metrics skip them through `mask`. The files on disk are unchanged, and TEMPEH's Multiface config reads the masks without this step (`remove_studio_background: False`), as its stored predictions did. `contact_sheets/<capture folder>_studio_background_76.png` under the mask root shows the pixels it takes out for 8870559, 002645310, 002757580 and 002914589.

### TEMPEH coarse meshes
`configs/tempeh/save_predictions_multiface.yml` runs the Ava-trained TEMPEH over every frame of every subset subject, training and held-out, at stride 1 (#71). It needs the Sapiens foreground masks under `mask_dir` (#70), because TEMPEH blacks out the background with them:
```bash
PYTHONPATH=$(pwd) PYOPENGL_PLATFORM=egl python condor/run.py configs/tempeh/save_predictions_multiface.yml
```
It writes `verts.npy` and 12 UV maps per frame to `data/tempeh_predictions/multiface/subset_stride1/multiface/<subject>/<sequence>/<frame>/`, about 4.3 GB for the subset's 5,094 frames. Point the `multiface` dataset's `coarse_mesh_directory` and `uv_directory` there. TEMPEH sees each camera zoomed to Ava-256's focal length, as MATCH does, and renders the UV maps with those cameras, so the dataset reads them without zooming them again.

The topology check (`tests/test_multiface_topology.py`) needs one subject's metadata and the tracked meshes of one sequence, about 40 MB:
```bash
condor/run.py configs/data/download_multiface_topology_check.gin
python -m pytest -q tests/test_multiface_topology.py
```

### Temporal fine-tune
`configs/match/train_temporal_match_multiface.gin` fine-tunes temporal MATCH on Multiface only (#72). It is the [temporal clip-training config](#temporal-match-clip-training-smoke-test) with Multiface data: the pretrained uv_res_1024 weights at 860k, spatial weights and Sapiens frozen, clips at stride 1 (30 fps), and the geometry and image losses at the pretrained Ava-256 weights, since Multiface has registered meshes. It restores the pretrained model's body-part loss masks, which include `Torso`, the label of the padding the dataset adds when it zooms each camera to Ava-256's focal length. Its clip length of 4 fits the RTX 4090; the [Hopper config](#fine-tune-on-hopper) uses the clip length measured on an A100 80GB.
- Training uses the 8 training subjects. The config lists the 3 held-out subjects in `HELDOUT_SUBJECTS` and excludes them, even if `assets/multiface/validation_ids.json` changes.
- Validation runs on clips of the held-out subjects' validation sentence, at the training clip length and stride, so checkpoints are chosen on clips like the training ones. The evaluation sentence is left out. Validation computes a clip's losses one frame at a time, as training does with gradient checkpointing. A second validation set, `multiface_train`, scores clips of the training subjects' training sentences on the same schedule, so the curves show the gap between training and held-out subjects (`validation_multiface_train/*` against `validation_multiface_val/*`). Choose checkpoints on `multiface_val` only. Each set scores `max_val_steps` clips per pass, the same clips every pass, and logs its duration and peak GPU memory (`validation_<set>/duration(s)`, `validation_<set>/Resources/GPU/peak_allocated(GB)`).
- `configs/match/train_temporal_match_multiface_temporal_loss.gin` adds the [trajectory smoothness loss](#temporal-trajectory-loss) for the 2x2 comparison (#42). Its weight, 2.5e-3, is 2.5x Ava-256's. At that weight the loss adds 0.11-0.12 per clip at initialization, as Ava-256's weight does on Ava-256 (0.08-0.14). At 30 fps, motion contributes little to the loss's terms; most of them is per-frame jitter, which does not shrink with the frame rate. So the terms are only about half Ava-256's, not 16x smaller. `configs/match/temporal_loss_multiface.gin` gives the measurements behind the weight.

Inputs: the subset under `data/multiface`, the Sapiens masks and segmentations under `data/sapiens_masks/multiface` and `data/sapiens_segmentations/multiface/sapiens_1b` (#70), the TEMPEH predictions under `data/tempeh_predictions/multiface/subset_stride1/multiface` (#71), and `assets/multiface/validation_ids.json` (see [Fine-tuning subset](#fine-tuning-subset)).

### Multiface smoke test
`configs/match/train_temporal_match_multiface_smoketest.gin` runs 4 clip steps of the fine-tune on clips of 4, then one validation pass and one checkpoint, on one GPU. It trains and validates on the smoke subject `002914589` (`smoke_test_subject` in the subset file), so it needs only that subject's images, masks, segmentations and TEMPEH predictions. It checks that the pipeline runs before a Hopper submission. It is not a real training run.
```bash
PYOPENGL_PLATFORM=egl PYTHONPATH=$(pwd) PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  torchrun --standalone --nnodes=1 --nproc-per-node=1 scripts/match/train_match.py \
  --gin_configs configs/match/train_temporal_match_multiface_smoketest.gin
```
Results go to `experiments/match/temporal_match_multiface_smoketest`. Delete that folder before rerunning, because a run resumes its own checkpoints. `configs/match/train_temporal_match_multiface_temporal_loss_smoketest.gin` is the same smoke test with the trajectory smoothness loss on. Both log the loss's unweighted terms, `training/temporal_xyz_loss` and `training/temporal_rgb_loss`.

On the RTX 4090 under WSL2, a step on a clip of 4 frames x 12 views takes ~8.5 s (the first ~25 s) and peaks at 14.7 GiB allocated (16.3 GiB reserved), with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`. The validation pass on one clip of 4 takes ~30 s, since it computes the clip's losses one frame at a time. The whole smoke test takes about 3 minutes, most of it loading the model.

### Fine-tune on Hopper
The fine-tune runs on GMU's Hopper cluster with one job submission (#73). `configs/match/train_temporal_match_multiface_hopper.gin` is the [temporal fine-tune](#temporal-fine-tune) with clips of 40 frames (1.33 s at 30 fps), the longest whose training and validation leave 10% of one A100 80GB free. `configs/match/train_temporal_match_multiface_temporal_loss_hopper.gin` is the same with the trajectory smoothness loss on. The 2x2's attention-off cells (#86), per-frame MATCH trained on the same clips with only its offset head training, are `configs/match/train_match_clips_multiface_hopper.gin` and `configs/match/train_match_clips_multiface_temporal_loss_hopper.gin`; they take their clips, data, validation sets and schedule from the temporal Hopper config. `scripts/hopper/train_temporal_match_multiface.sbatch` trains any of the four, data parallel on two A100 80GB, from the repo root:
```bash
sbatch scripts/hopper/train_temporal_match_multiface.sbatch            # temporal, trajectory smoothness loss off
sbatch scripts/hopper/train_temporal_match_multiface.sbatch configs/match/train_temporal_match_multiface_temporal_loss_hopper.gin
# with the hopper skill: hop submit scripts/hopper/train_temporal_match_multiface.sbatch --tag multiface
```
Arguments after the config go to `scripts/match/train_match.py`, e.g. `--gin_bindings "NAME = '<run>'"`. `hop submit` passes no arguments, so the 2x2's full runs each have a job file of their own, `scripts/hopper/train_multiface_2x2_{temporal,temporal_loss,match_clips,match_clips_temporal_loss}.sbatch`. Each trains its cell's config with the training job's resources into its own folder, `experiments/match/{temporal_match_multiface,temporal_match_multiface_temporal_loss,match_clips_multiface,match_clips_multiface_temporal_loss}_2x2`, which no short run used, e.g. `hop submit scripts/hopper/train_multiface_2x2_temporal.sbatch --tag 2x2-temporal`. The job links `data/`, `assets/` and `experiments/` from `$SCRATCH/match` into the checkout (from `$HOPPER_OUT` under `hop submit`), so the configs' paths resolve there and checkpoints go to `$SCRATCH/match/experiments/match/<NAME>`. `gpuq` ends a job after 5 days, and a run's step budget fits one job. Submitting again resumes the run from its latest checkpoint, saved every 250 steps.

**GPUs and step budget (#82).** Each run trains on 2 A100 80GB with one training process per GPU and one clip per GPU, so 2 clips per step. Hopper allows 8 A100 80GB per user, so the 2x2's four runs fit at once and use all of them; an eval job on an A100 80GB then waits for a run to end. H100s (`contrib-H100`) were not used: jobs there waited days on priority, and their step time was never measured. In `configs/match/train_temporal_match_multiface_hopper.gin`:
- Measured by the 2-GPU check job 4357202 (8 steps of each cell at clip 40):

  | cell | step | training peak (allocated / reserved) | validation clip | validation peak |
  |---|---|---|---|---|
  | temporal | 71.4 s | 68.0 / 72.7 GiB | 392-402 s | 62.8 / 69.9 GiB |
  | attention off, loss on | 48.5 s | 44.3 / 51.0 GiB | 397-415 s | 62.6 / 69.9 GiB |
  | attention off, loss off | 48.4 s | 44.3 / 50.9 GiB | 383-406 s | 62.6 / 69.3 GiB |

  A data-parallel step costs what #73 measured for one A100 80GB. The job's host memory peaked at 81.5 GB.
- `max_train_steps = 4_000`, set by the slowest cell, since all four share it: 4,000 steps at 71.4 s is 79.3 h. Add 16 validation passes of at most 67 min and about 15 min of startup, and a temporal run takes 97.4 h, 81% of the 5 days. The attention-off cells take about 72 h. That is 8,000 clips, about 2.6 passes over the 3,033 training clips of 40 frames.
- `eval_freq = 250`, 16 points per validation curve. Validation is split over the GPUs: each scores `max_val_steps = 5` clips of each set, so a pass scores 10 clips per set, the count #72 chose.
- `save_freq = 250`: a checkpoint at every validated step, since checkpoints are chosen on held-out validation. A resubmission after a failure loses at most about 5 h. `gpuq` does not preempt.
- `NUM_WORKERS = 4` training workers and `VAL_NUM_WORKERS = 1` per validation set, per GPU. The job asks for 16 CPUs and 128G, 1.57 times the measured peak, so two runs can share a node.
`tests/test_multiface_training_configs.py` checks the budget, the validation schedule, the GPU request and the host-memory request against these numbers.

**Check before the full runs.** `scripts/hopper/check_multiface_training_2gpu.sbatch` runs 8 steps of each cell on the full runs' GPUs and setup: the temporal cell, then the two attention-off cells (about 1.5 h). Each validates 1 clip per set per GPU and saves one checkpoint, into `experiments/match/check_2gpu_<cell>_<job id>`. The job log prints each step's duration and peak GPU memory and each validation set's duration and peak memory; Slurm's end-of-job email gives the job's host memory peak; `sacct`'s MaxRSS counts the memory the DataLoader workers share with their training process once per process (231 GiB against 81.5 GB for job 4357202). If the step time changes, update the config's header, its budget and the tests' `STEP_S` together.

**Measured clip length.** `gpuq` has A100 80GB cards (`A100.80gb`, 4 per node on 10 nodes) and A100 40GB cards (`A100.40gb`, 8 per node on 2 nodes). Short runs of the smoke config on one A100 80GB (6 steps and one validation clip each) measured the peak allocated memory that training logs (`Resources/GPU/peak_allocated(GB)`):

| clip length | training step | validation, 1 clip | host RAM (job MaxRSS) |
|---|---|---|---|
| 8 | 21.2 GiB, 14 s | 17.6 GiB, 53 s | |
| 12 | 27.0 GiB, 21 s | 20.7 GiB, 72 s | |
| 16 | 32.8 GiB, 28 s | 26.7 GiB, 96 s | |
| 18 | 35.7 GiB, 32 s | 29.7 GiB, 108 s | |
| 20 | 38.6 GiB, 36 s | 32.7 GiB, 125 s | |
| 24 | 44.3 GiB, 42 s | 38.7 GiB, 151 s | under 96 GiB |
| 32 | 56.0 GiB, 57 s | 50.7 GiB, 214 s | 127 GiB |
| 36 | 62.3 GiB, 64 s | 56.7 GiB, 236 s | 125 GiB |
| 40 | 68.6 GiB, 71 s | 62.7 GiB, 270 s | 147 GiB |
| 48 | out of GPU memory | | |

Memory grows by about 1.45 GiB per frame on top of 9.6 GiB, far less than the 4.2 GiB per frame estimated from the 4090. 40 frames leave 10.6 GiB of the card's 79.2 GiB free, more than 10% of its 80 GB; 44 would leave about 4.8 GiB. DataLoader workers hold whole clips, so host memory matters too: with 8 training and 2 validation workers, a job with 96G was killed at 32 frames (the nodes have 488 GiB for 4 cards). `tests/test_multiface_training_configs.py` holds these measurements and accepts only a measured clip length with that headroom and a `--mem` above the workers' measured host memory. Longer clips cost proportionally more: a step takes about 1.8 s per frame, a validation pass of 10 clips takes about 45 minutes at 40 frames, and each sequence-inference window must match the training clip length (#65). More GPUs add clips per step (`BATCH_SIZE` is clips per GPU), not frames per clip.

**Environment.** The job activates the conda env `match` from `~/miniforge`. The env is the local `match` env packed with [conda-pack](https://conda.github.io/conda-pack/): its CUDA extensions (gsplat, dqtorch) are built for sm_80 and sm_90, so they run on the A100. gsplat compiles its CUDA extension on first use, one build per kind of card, in `~/.cache/torch_extensions/sm_<compute capability>`. Each training job copies that build into a temp dir of its own on the node's local disk and never writes the shared one: a rebuild in the shared folder on NFS replaced the library under running jobs, which died of SIGBUS (#83). The job builds its copy (about 3 minutes if the copy is stale or missing) before starting the training processes, which all load it. That temp dir is also `TMPDIR`, where MatchRunner stages the pretrained model and checkpoints; it is removed when the job ends. Unpack it with `mkdir -p ~/miniforge/envs/match && tar -xzf match-env.tar.gz -C ~/miniforge/envs/match && ~/miniforge/envs/match/bin/python ~/miniforge/envs/match/bin/conda-unpack` (about 40 minutes on `$HOME`). Training renders nothing through X, so it runs without its virtual X display where Xvfb is missing (Hopper's login nodes) or cannot start (a second job on the same GPU node asking for display `:99`). LPIPS loads torchvision's VGG16 weights from `~/.cache/torch/hub/checkpoints`. They were downloaded there on the login node, though the GPU nodes reached the internet in 2026-12.

**Data** in `$SCRATCH/match`:
- `data/multiface`: the [fine-tuning subset](#fine-tuning-subset), downloaded on Hopper itself. A CPU job array with one task per subject fetched all 244 GB in 15 minutes (compute nodes reach the release), and every task passed the script's per-frame check. Each task runs `scripts/data/download_multiface.py --subset <one-subject subset file> --dest $SCRATCH/match/data/multiface`.
- `data/sapiens_masks/multiface`, `data/sapiens_segmentations/multiface` and `data/tempeh_predictions/multiface/subset_stride1/multiface`, and the assets training loads (the pretrained uv_res_1024 model, the Sapiens 1B encoder, `assets/ava256`, `assets/sapiens/segmentation_labels.json`, `assets/multiface/validation_ids.json`, and a few FLAME and NeRSemble files that importing MATCH reads), are uploaded from a local checkout:
  ```bash
  scripts/hopper/upload_multiface.sh <user>@hopper.orc.gmu.edu
  ```
  It uses an SSH connection that is already open (the hopper skill's `hop open`) and never logs in itself. Rerun it after regenerating masks, segmentations or TEMPEH predictions: it compares files by checksum and sends only the changed ones. It deletes nothing on Hopper.
- `data/ava-256/20230807--0839--TCE049` (the quickstart capture with the held-out cameras, 2.0 GB) and TEMPEH's predictions for TCE049's eval segments (790 MB), for the [TCE049 sequence evals](#tce049-sequence-evals-on-hopper), are uploaded the same way with `scripts/hopper/upload_tce049.sh <user>@hopper.orc.gmu.edu`.

### Multiface sequence evals of the fine-tuned checkpoints
`scripts/hopper/eval_multiface_2x2_attention_off.sbatch` runs the 2x2's attention-off runs (`match_clips_multiface_2x2` and `match_clips_multiface_temporal_loss_2x2`, #86) at checkpoint 003500, chosen on `multiface_val`, on the four Multiface eval sequences, one array task per run and sequence. It uses `eval_multiface_baseline.sbatch`'s card and limits, so the outputs (`experiments/match/eval_sequence/ticket86_<run>_003500/<sequence>`) compare directly with pretrained per-frame MATCH. Submit it with `hop submit scripts/hopper/eval_multiface_2x2_attention_off.sbatch --tag eval-2x2-attention-off`.

`eval_multiface_2x2_temporal_loss.sbatch` does the same for the attention-on cell with the trajectory loss (`temporal_match_multiface_temporal_loss_2x2`) at checkpoint 001000, its lowest `multiface_val` loss, in sliding windows of 40 on one A100 80GB. For the TCE049 no-regression check, `eval_tce049_2x2_attention_off.sbatch` and `eval_tce049_2x2_temporal_loss.sbatch` run these checkpoints on the six TCE049 sequences of `eval_tce049.sbatch`.

### TCE049 sequence evals on Hopper
The fine-tune must not get worse on Ava-256 (#77): image quality on the held-out cameras and correspondence error on TCE049 are compared against pretrained per-frame MATCH. A Multiface checkpoint runs on windows of its training clip length, 40 frames, which don't fit on a 24 GB card, so these evals run on Hopper (#83). `scripts/hopper/eval_tce049.sbatch <output folder> [eval_sequence.py arguments]` runs one array task per sequence: all 40 frames of `SEN_a_good_morrow_to_you_my_boy`, and the five 40-frame motion windows of `configs/match/eval_sequence_motion_TCE049.gin` without that config's diagnostics. Each writes to `<output folder>/<segment>`. `hop submit` passes no arguments, so a job file calls it for each model: `eval_tce049_baseline.sbatch` (pretrained per-frame MATCH) and `eval_tce049_temporal_init.sbatch` (temporal MATCH at initialization, clip length 40, on `SEN_a_good_morrow`, where one window covers the whole segment). For a fine-tuned checkpoint, copy one and bind `TEMPORAL`, `Options.clip_length`, `MODEL_PATH` and `CKPT`. TCE049 is 7.5 fps: report its flicker and jitter, don't judge them, and never choose a checkpoint on it. Tabulate runs with `python -m match.sequence_eval.table <run folder>...`.

## License
MATCH is distributed under the MIT license. However, it builds on the third party software [GEM](https://github.com/Zielon/GEM/blob/main/LICENSE), [pyrender](https://github.com/mmatl/pyrender/blob/master/LICENSE), [sapiens](https://github.com/facebookresearch/sapiens/blob/main/LICENSE), and [TEMPEH](https://github.com/TimoBolkart/TEMPEH/blob/main/LICENSE) for which different licenses may apply. If you use their code, please make sure to obey the respective licenses. 

## 📖 Citation

```tex
@inproceedings{prinzler2026match,
  title={Feed-forward Gaussian Registration for Head Avatar Creation and Editing},
  author={Prinzler, Malte and Gotardo, Paulo and Tang, Siyu and Bolkart, Timo},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  year={2026}
}
```


