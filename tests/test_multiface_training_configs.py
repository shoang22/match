"""The temporal fine-tune configs on Multiface (#72): the fine-tune, its trajectory smoothness loss on/off variants
and their single-GPU smoke tests, as scripts/match/train_match.py parses them.

They include the pretrained uv_res_1024 config, so they need assets/.

    CUDA_VISIBLE_DEVICES= conda run -n match python -m pytest -q tests/test_multiface_training_configs.py
"""
import json
from pathlib import Path

import pytest

if not Path('assets').exists():
  pytest.skip('assets/ is missing; see the worktree section of CLAUDE.md', allow_module_level=True)

from training_configs import parsed_options  # noqa: E402

PRETRAINED_CONFIG = 'assets/pretrained_models/match/uv_res_1024/config_0.gin'
AVA_CONFIG = 'configs/match/train_temporal_match.gin'
AVA_TEMPORAL_LOSS_CONFIG = 'configs/match/train_temporal_match_temporal_loss.gin'
CONFIG = 'configs/match/train_temporal_match_multiface.gin'
TEMPORAL_LOSS_CONFIG = 'configs/match/train_temporal_match_multiface_temporal_loss.gin'
SMOKE_CONFIG = 'configs/match/train_temporal_match_multiface_smoketest.gin'
TEMPORAL_LOSS_SMOKE_CONFIG = 'configs/match/train_temporal_match_multiface_temporal_loss_smoketest.gin'


def subset() -> dict:
  with open('configs/data/multiface_subset.json') as f:
    return json.load(f)


def train_dataset(opt) -> dict:
  return opt.train_loader_params['kwargs']['dataset_kwargs']


def test_the_fine_tune_trains_temporal_match_from_the_pretrained_weights_with_the_backbone_frozen():
  opt = parsed_options(CONFIG)
  dataset = train_dataset(opt)

  assert opt.train_loader_params['cls'] == 'multiface'  # Multiface only
  assert opt.temporal and opt.temporal_freeze_spatial and opt.temporal_spatial_lr is None
  assert opt.load_pretrained_model == 'assets/pretrained_models/match/uv_res_1024'
  assert opt.load_pretrained_model_ckpt == 860_000
  # clips at Multiface's 30 fps: every frame, never skipping one
  assert dataset['clip_length'] == opt.clip_length >= 3 and dataset['clip_stride'] == 1
  assert dataset['frame_stride'] == 1
  assert opt.num_input_views == opt.num_views == opt.num_render_views == 12
  # a fine-tune from step 0 must not redo the pretrained run's geometry-only phase and LPIPS warmup
  assert opt.geom_only_steps == 0 and opt.lpips_warmup_end == 0


def test_the_fine_tune_weighs_geometry_and_image_losses_as_the_pretrained_model_on_ava256():
  # Multiface has registered meshes, so the geometry losses are on, at the pretrained Ava-256 weights
  opt, pretrained = parsed_options(CONFIG), parsed_options(PRETRAINED_CONFIG)

  assert opt.mesh_vert_weight == pretrained.mesh_vert_weight[0] == 1e-3  # the lists are [Ava-256, NeRSemble]
  assert opt.xyz_weight == pretrained.xyz_weight[0] == 1e-3
  for k in ('l1_weight', 'ssim_weight', 'lpips_weight', 'render_weight', 'scale_weight'):
    assert getattr(opt, k) == getattr(pretrained, k), k


def test_the_fine_tune_keeps_the_zoom_padding_and_the_pretrained_body_parts_out_of_the_image_losses():
  # train_temporal_match.gin turns the body-part loss masks off; the Multiface dataset labels the padding of its zoom
  # with a class that must stay in them, or the padding is supervised as black background
  from match.data.multiface_dataset import NOLOSS_SEGMENTATION_CLASS
  opt, pretrained = parsed_options(CONFIG), parsed_options(PRETRAINED_CONFIG)

  assert NOLOSS_SEGMENTATION_CLASS in opt.noloss_masks
  assert opt.noloss_masks == pretrained.noloss_masks
  for dataset in [train_dataset(opt)] + [p['kwargs']['dataset_kwargs'] for p in opt.val_loader_params]:
    assert dataset['sapiens_segmentation_directory'] == 'data/sapiens_segmentations/multiface/sapiens_1b'


def multiface_subjects_kept(dataset_kwargs, subjects, root) -> set[str]:
  """The subjects among `subjects` that the Multiface dataset keeps with `dataset_kwargs`'s subject split: one synthetic
  one-frame capture per subject, built through the registry, read by indexing."""
  import synthetic_multiface as synth
  from match import data
  for subject in sorted(subjects):
    synth.write_capture(root / 'multiface', root / 'masks', subject=subject, sequences={'SEN_first_sentence': 1})
  split = {k: dataset_kwargs[k] for k in ('training', 'exclude_subjects', 'only_subjects') if k in dataset_kwargs}
  dataset = data.get_dataset_cls('multiface')(
      root_path=str(root / 'multiface'), mask_directory=str(root / 'masks'), height=128, width=83,
      camera_angles=synth.AVA_CAMERA_ANGLES, require_segmentation=False, **split)
  return {dataset[i]['subject'] for i in range(len(dataset))}


@pytest.mark.parametrize('training', [True, None], ids=['split', 'no-split'])
def test_the_fine_tune_lists_the_heldout_subjects_and_never_trains_on_them(tmp_path, training):
  # with training=None the dataset keeps everyone, as if the validation-ids asset were missing or changed: the config's
  # own list must still keep the held-out subjects out
  heldout, everyone = set(subset()['heldout_subjects']), set(subset()['subjects'])
  dataset = dict(train_dataset(parsed_options(CONFIG)), training=training)

  assert set(dataset['exclude_subjects']) == heldout
  assert multiface_subjects_kept(dataset, everyone, tmp_path) == everyone - heldout


def validation_sets(opt) -> dict:
  return {val['name']: val for val in opt.val_loader_params}


HELDOUT_VALIDATION, TRAINING_VALIDATION = 'multiface_val', 'multiface_train'


def test_validation_scores_clips_of_the_heldout_subjects_at_the_training_frame_rate(tmp_path):
  opt = parsed_options(CONFIG)
  train = train_dataset(opt)
  heldout, everyone = set(subset()['heldout_subjects']), set(subset()['subjects'])
  val = validation_sets(opt)[HELDOUT_VALIDATION]
  dataset = val['kwargs']['dataset_kwargs']

  assert val['cls'] == 'multiface'
  assert multiface_subjects_kept(dataset, everyone, tmp_path / 'subjects') == heldout
  assert (dataset['clip_length'], dataset['clip_stride'], dataset['frame_stride']) == (
      train['clip_length'], train['clip_stride'], 1)
  # checkpoints are not chosen on the sequence that evaluates them
  assert subset()['evaluation']['sequence'] in dataset['skip_sequences']


def test_validation_scores_training_subject_clips_next_to_the_heldout_ones(tmp_path):
  # 13 subjects can overfit (#77): the gap between training and held-out subjects is logged on the same schedule,
  # on clips like the training ones, and every pass scores the same clips
  opt = parsed_options(CONFIG)
  train = train_dataset(opt)
  everyone = set(subset()['subjects'])
  sets = validation_sets(opt)
  dataset = sets[TRAINING_VALIDATION]['kwargs']['dataset_kwargs']

  assert set(sets) == {HELDOUT_VALIDATION, TRAINING_VALIDATION}
  assert sets[TRAINING_VALIDATION]['cls'] == 'multiface'
  assert multiface_subjects_kept(dataset, everyone, tmp_path) == multiface_subjects_kept(train, everyone, tmp_path)
  assert (dataset['clip_length'], dataset['clip_stride'], dataset['frame_stride']) == (
      train['clip_length'], train['clip_stride'], 1)
  for k in ('root_path', 'mask_directory', 'sapiens_segmentation_directory', 'uv_directory', 'coarse_mesh_directory',
            'require_segmentation', 'camera_angles', 'head_crop', 'height', 'width'):
    assert dataset[k] == sets[HELDOUT_VALIDATION]['kwargs']['dataset_kwargs'][k], k
  for val in sets.values():
    assert val['kwargs']['dataset_kwargs']['deterministic_shuffle']


def test_the_fine_tune_trains_without_the_trajectory_smoothness_loss():
  assert parsed_options(CONFIG).temporal_loss_weight == 0


def test_the_trajectory_smoothness_variant_is_the_fine_tune_plus_the_loss():
  base, opt = parsed_options(CONFIG), parsed_options(TEMPORAL_LOSS_CONFIG)

  assert opt.temporal_loss_weight > 0
  for k in ('temporal', 'clip_length', 'temporal_freeze_spatial', 'train_loader_params', 'val_loader_params',
            'optimizer', 'lr_scheduler', 'load_pretrained_model', 'load_pretrained_model_ckpt', 'grad_checkpoint',
            'num_input_views', 'num_render_views', 'geom_only_steps', 'max_train_steps', 'mesh_vert_weight',
            'xyz_weight', 'noloss_masks'):
    assert getattr(opt, k) == getattr(base, k), k
  assert opt.base_folder != base.base_folder


# The pretrained model's unweighted trajectory terms per clip of 4 at initialization (training/temporal_xyz_loss in mm^2,
# training/temporal_rgb_loss), as logged by the smoke runs: Ava-256 TCE049 at 7.5 fps and Multiface 002914589 at 30 fps.
AVA_TERMS_AT_INIT = [(18.46, 0.0656), (10.27, 0.1010), (12.94, 0.1222), (30.15, 0.0723)]
MULTIFACE_TERMS_AT_INIT = [(9.49, 0.0338), (6.15, 0.0428), (7.84, 0.0346), (9.17, 0.0403)]


def weighted_trajectory_loss(opt, xyz, rgb) -> float:
  return opt.temporal_loss_weight * (xyz + opt.temporal_loss_rgb_weight * rgb)


def test_the_trajectory_smoothness_weight_is_rebalanced_for_30_fps_not_reused_from_ava256():
  # Ava-256's weight was set on clips at 7.5 fps, where the loss adds 0.08-0.15 per clip at initialization. On 30 fps
  # Multiface clips the terms at initialization are about half as large, so Ava-256's weight would add less; the
  # Multiface weight is set so that the loss adds the same at initialization. The colour term keeps its ratio to the
  # position term.
  ava, opt = parsed_options(AVA_TEMPORAL_LOSS_CONFIG), parsed_options(TEMPORAL_LOSS_CONFIG)
  on_ava = [weighted_trajectory_loss(ava, *terms) for terms in AVA_TERMS_AT_INIT]

  assert opt.temporal_loss_weight != ava.temporal_loss_weight
  assert opt.temporal_loss_rgb_weight == ava.temporal_loss_rgb_weight
  for terms in MULTIFACE_TERMS_AT_INIT:
    assert min(on_ava) <= weighted_trajectory_loss(opt, *terms) <= max(on_ava), terms


def test_the_smoke_config_trains_a_few_steps_on_clips_of_4_of_one_multiface_subject():
  default, smoke = parsed_options(CONFIG), parsed_options(SMOKE_CONFIG)
  dataset = train_dataset(smoke)

  assert smoke.max_train_steps <= 10 and smoke.save_freq <= smoke.max_train_steps
  assert smoke.eval_freq <= smoke.max_train_steps and smoke.max_val_steps == 1
  assert smoke.train_loader_params['cls'] == 'multiface'
  assert dataset['only_subjects'] == [subset()['smoke_test_subject']]
  assert dataset['clip_length'] == smoke.clip_length == 4 and dataset['clip_stride'] == 1
  assert dataset['frame_stride'] == 1
  # the smoke subject has registered meshes, so the geometry losses stay on
  assert smoke.mesh_vert_weight > 0 and smoke.xyz_weight > 0
  for val in smoke.val_loader_params:
    val_dataset = val['kwargs']['dataset_kwargs']
    assert val_dataset['only_subjects'] == [subset()['smoke_test_subject']]
    assert (val_dataset['clip_length'], val_dataset['clip_stride']) == (4, 1)
  for k in ('temporal', 'grad_checkpoint', 'temporal_freeze_spatial', 'temporal_spatial_lr', 'load_pretrained_model',
            'load_pretrained_model_ckpt', 'num_input_views', 'num_views', 'num_render_views', 'optimizer',
            'noloss_masks', 'temporal_loss_weight', 'mesh_vert_weight', 'xyz_weight'):
    assert getattr(smoke, k) == getattr(default, k), k
  assert smoke.base_folder != default.base_folder


def test_the_trajectory_smoothness_smoke_config_is_its_config_on_the_smoke_setup():
  opt, smoke, base_smoke = (
      parsed_options(TEMPORAL_LOSS_CONFIG), parsed_options(TEMPORAL_LOSS_SMOKE_CONFIG), parsed_options(SMOKE_CONFIG))

  for k in ('temporal', 'temporal_loss_weight', 'temporal_loss_rgb_weight', 'optimizer', 'temporal_freeze_spatial',
            'load_pretrained_model', 'grad_checkpoint', 'num_input_views', 'num_render_views', 'noloss_masks'):
    assert getattr(smoke, k) == getattr(opt, k), k
  for k in ('train_loader_params', 'val_loader_params', 'max_train_steps', 'lr_scheduler', 'xyz_weight',
            'mesh_vert_weight'):
    assert getattr(smoke, k) == getattr(base_smoke, k), k
  assert smoke.base_folder not in (opt.base_folder, base_smoke.base_folder)


HOPPER_CONFIG = 'configs/match/train_temporal_match_multiface_hopper.gin'
HOPPER_TEMPORAL_LOSS_CONFIG = 'configs/match/train_temporal_match_multiface_temporal_loss_hopper.gin'
HOPPER_JOB = 'scripts/hopper/train_temporal_match_multiface.sbatch'

# Short runs of the smoke config on one Hopper A100 80GB (79.2 GiB for tensors), #73: clip length -> peak allocated GiB
# of a training step and of the validation pass on one clip, as torch.cuda.max_memory_allocated reports them.
A100_80GB_PEAK_GIB = {
    8: (21.18, 17.62), 12: (26.97, 20.65), 16: (32.76, 26.65), 18: (35.66, 29.66), 20: (38.55, 32.66),
    24: (44.34, 38.67), 32: (56.01, 50.69), 36: (62.29, 56.69), 40: (68.56, 62.70),
}
# 48 ran out of GPU memory at its first step; 44 was not measured (about 74.4 GiB by the trend, inside the headroom).
A100_80GB_GIB = 79.2
HEADROOM_GIB = 0.1 * 80e9 / 2 ** 30  # 10% of the card's 80 GB: fragmentation, the allocator's reserve, variation
HOST_HEADROOM = 1.25  # host memory requested over measured


def test_the_hopper_fine_tune_uses_the_longest_measured_clip_that_fits_one_a100_80gb_with_headroom():
  opt = parsed_options(HOPPER_CONFIG)
  fits = [length for length, (train, val) in A100_80GB_PEAK_GIB.items()
          if max(train, val) <= A100_80GB_GIB - HEADROOM_GIB]

  assert opt.clip_length == max(fits)
  # validation scores clips at the training length, so its peak was measured at that length too
  for dataset in [train_dataset(opt)] + [p['kwargs']['dataset_kwargs'] for p in opt.val_loader_params]:
    assert (dataset['clip_length'], dataset['clip_stride']) == (opt.clip_length, 1)


def test_the_hopper_fine_tune_is_the_fine_tune_with_longer_clips():
  base, opt = parsed_options(CONFIG), parsed_options(HOPPER_CONFIG)

  for k in ('temporal', 'temporal_freeze_spatial', 'temporal_spatial_lr', 'grad_checkpoint', 'optimizer',
            'lr_scheduler', 'load_pretrained_model', 'load_pretrained_model_ckpt', 'num_input_views', 'num_render_views',
            'geom_only_steps', 'mesh_vert_weight', 'xyz_weight', 'noloss_masks', 'temporal_loss_weight'):
    assert getattr(opt, k) == getattr(base, k), k
  for split in ('only_subjects', 'exclude_subjects', 'training', 'root_path', 'uv_directory', 'mask_directory'):
    assert train_dataset(opt).get(split) == train_dataset(base).get(split), split
  assert opt.base_folder != base.base_folder


def test_the_hopper_trajectory_smoothness_variant_is_the_hopper_fine_tune_plus_the_loss():
  hopper, opt, loss = (
      parsed_options(HOPPER_CONFIG), parsed_options(HOPPER_TEMPORAL_LOSS_CONFIG), parsed_options(TEMPORAL_LOSS_CONFIG))

  assert (opt.temporal_loss_weight, opt.temporal_loss_rgb_weight) == (
      loss.temporal_loss_weight, loss.temporal_loss_rgb_weight)
  for k in ('clip_length', 'train_loader_params', 'val_loader_params', 'optimizer', 'noloss_masks'):
    assert getattr(opt, k) == getattr(hopper, k), k
  assert opt.base_folder not in (hopper.base_folder, loss.base_folder)


def sbatch_options(path) -> dict:
  return dict(line[len('#SBATCH '):].split('#')[0].strip().split('=', 1)
              for line in Path(path).read_text().splitlines() if line.startswith('#SBATCH --'))


# #82: an H100 step at clip 40 was not measured (contrib-H100 jobs waited days on priority), so each run trains data
# parallel on 2 A100 80GB, the card its clip length was measured on, on gpuq, which does not preempt. Hopper allows 8
# A100 80GB per user: the four runs of the 2x2 at 2 each use all of them.
GPUS_PER_RUN = 2
A100_80GB_PER_USER, RUNS = 8, 4


def test_one_hopper_job_trains_the_hopper_fine_tune_on_two_of_the_cards_its_clip_length_was_measured_on():
  options = sbatch_options(HOPPER_JOB)

  assert (options['--partition'], options['--qos']) == ('gpuq', 'gpu')
  assert options['--gres'] == f'gpu:A100.80gb:{GPUS_PER_RUN}'
  assert RUNS * GPUS_PER_RUN <= A100_80GB_PER_USER
  assert HOPPER_CONFIG in Path(HOPPER_JOB).read_text()


# Host memory of a run on 2 A100 80GB at clip 40 (check job 4357202, 4 training and 1 per validation set DataLoader
# workers per GPU, all three cells): 81.5 GB at its peak, Slurm's figure for the job's memory. sacct's MaxRSS (231 GiB)
# counts the pages the workers share with their training process once per process. A100.80gb nodes have 488 GiB for
# their 4 cards.
HOST_PEAK_2GPU_GIB = 81.5
# The first full run (4357963, temporal cell) was killed for host memory at 128G: after 250 steps (5 h), in its first
# validation pass (5 clips per set per GPU, against the check's 1).
HOST_OOM_FULL_RUN_GIB = 128
A100_80GB_NODE_GIB, A100_80GB_PER_NODE = 488, 4


def dataloader_workers(opt) -> int:
  """DataLoader workers per training process: the training set's and one pool per validation set."""
  return (opt.train_loader_params['kwargs']['dataloader_kwargs']['num_workers']
          + sum(p['kwargs']['dataloader_kwargs']['num_workers'] for p in opt.val_loader_params))


def test_one_hopper_job_asks_for_the_host_memory_a_run_was_measured_to_use_with_headroom_and_no_more():
  mem = sbatch_options(HOPPER_JOB)['--mem']

  assert mem.endswith('G')
  # more than the 8-step check's peak, and more than a full run was killed at
  assert HOST_HEADROOM * HOST_PEAK_2GPU_GIB <= int(mem[:-1])
  assert int(mem[:-1]) > HOST_OOM_FULL_RUN_GIB
  # two runs of 2 GPUs share a node of 4
  assert (A100_80GB_PER_NODE // GPUS_PER_RUN) * int(mem[:-1]) <= A100_80GB_NODE_GIB


def test_one_hopper_job_has_a_cpu_for_each_training_process_and_each_of_its_workers():
  opt = parsed_options(HOPPER_CONFIG)

  assert int(sbatch_options(HOPPER_JOB)['--cpus-per-task']) >= GPUS_PER_RUN * (1 + dataloader_workers(opt))


def test_validation_loads_clips_with_one_worker_per_set_on_hopper():
  # a validation clip takes minutes on the GPU (383-415 s at 40 on 2 A100 80GB), so one worker per set keeps up
  for val in parsed_options(HOPPER_CONFIG).val_loader_params:
    assert val['kwargs']['dataloader_kwargs']['num_workers'] == 1


# The step budget (#82), from the 2-GPU check job 4357202 (2 A100 80GB, clip 40, steps 2-8): a training step of the
# temporal cell takes 71.4 s (the attention-off cells 48.5 s; the budget is set by the slowest cell, since all cells
# share it), the same as #73's on one A100 80GB. Validating one clip of a set took 383-415 s on each GPU, loading the
# clip included. Validation is split over the GPUs: each process scores max_val_steps clips of each set, at the same
# time as the other. The temporal cell started training 7.5 min after torchrun, and its first step took 375 s.
STEP_S, VALIDATION_CLIP_S = 71.4, 400
STARTUP_S = 15 * 60  # environment, data index, model, the first step's warm-up
JOB_S = 5 * 24 * 3600  # gpuq's limit: one job
BUDGET_SHARE = 0.85  # slack for the estimates, checkpoint saves and slower nodes
VALIDATION_POINTS = 15  # at least this many points on each validation curve
CLIPS_PER_VALIDATION_SET = 10  # per pass, as #72 chose


def run_seconds(opt) -> float:
  passes = opt.max_train_steps // opt.eval_freq
  validation_pass_s = len(opt.val_loader_params) * opt.max_val_steps * VALIDATION_CLIP_S
  return STARTUP_S + opt.max_train_steps * STEP_S + passes * validation_pass_s


@pytest.mark.parametrize('config', [HOPPER_CONFIG, HOPPER_TEMPORAL_LOSS_CONFIG])
def test_a_hopper_run_trains_its_step_budget_with_its_validation_passes_inside_one_job(config):
  opt = parsed_options(config)

  assert opt.max_train_steps != 100_000  # the placeholder
  assert run_seconds(opt) <= BUDGET_SHARE * JOB_S
  # the budget isn't left mostly unused: another validation interval of steps would not fit
  assert run_seconds(opt) + opt.eval_freq * STEP_S + len(opt.val_loader_params) * opt.max_val_steps * VALIDATION_CLIP_S > (
      BUDGET_SHARE * JOB_S)


def test_a_hopper_run_validates_often_enough_for_curves_on_the_same_clips_as_a_single_gpu_pass():
  opt = parsed_options(HOPPER_CONFIG)

  assert opt.max_train_steps % opt.eval_freq == 0  # the last step is validated
  assert opt.max_train_steps // opt.eval_freq >= VALIDATION_POINTS
  assert opt.early_eval == 0 and not opt.initial_eval
  assert opt.max_val_steps * GPUS_PER_RUN == CLIPS_PER_VALIDATION_SET


def test_a_hopper_run_saves_a_checkpoint_at_every_validated_step():
  # checkpoints are chosen on held-out validation (#85), so each validated step needs its checkpoint; a resubmission
  # after a failure then loses at most one validation interval
  opt = parsed_options(HOPPER_CONFIG)

  assert opt.eval_freq % opt.save_freq == 0
  assert opt.save_freq * STEP_S <= 6 * 3600


# The 2x2's attention-off cells on Multiface (#86): per-frame MATCH trained on the Hopper fine-tune's clips with only its
# offset head training, trajectory smoothness loss off and on, so that every cell of the 2x2 has seen the same data.
PER_FRAME_HOPPER_CONFIG = 'configs/match/train_match_clips_multiface_hopper.gin'
PER_FRAME_HOPPER_TEMPORAL_LOSS_CONFIG = 'configs/match/train_match_clips_multiface_temporal_loss_hopper.gin'
AVA_PER_FRAME_CONFIG = 'configs/match/train_match_clips_temporal_loss.gin'


def test_the_attention_off_cell_trains_only_per_frame_matchs_offset_head_at_its_lower_learning_rate():
  temporal, opt, ava = (
      parsed_options(HOPPER_CONFIG), parsed_options(PER_FRAME_HOPPER_CONFIG), parsed_options(AVA_PER_FRAME_CONFIG))

  assert not opt.temporal  # no temporal attention
  assert opt.train_offset_head_only  # spatial weights frozen but for the offset head; Sapiens is never trained
  assert opt.fine_tune  # step 0 from the pretrained weights, not the pretrained run's optimizer and step
  assert opt.optimizer == ava.optimizer  # Ava-256's per-frame-on-clips learning rate
  assert opt.optimizer['lr'] < temporal.optimizer['lr']
  assert opt.temporal_loss_weight == 0
  assert opt.base_folder not in (temporal.base_folder, ava.base_folder)


# what the 2x2's cells share: the data, clips and held-out subjects, both validation sets, the losses and the schedule
SHARED_WITH_THE_TEMPORAL_CELLS = (
    'clip_length', 'train_loader_params', 'val_loader_params', 'load_pretrained_model', 'load_pretrained_model_ckpt',
    'grad_checkpoint', 'num_input_views', 'num_views', 'num_render_views', 'geom_only_steps', 'lpips_warmup_end',
    'mesh_vert_weight', 'xyz_weight', 'l1_weight', 'ssim_weight', 'lpips_weight', 'noloss_masks', 'lr_scheduler',
    'max_train_steps', 'save_freq', 'eval_freq', 'early_eval', 'early_eval_freq', 'max_val_steps', 'n_vissamples')


def test_the_attention_off_cell_trains_on_the_temporal_cells_clips_data_and_schedule():
  temporal, opt = parsed_options(HOPPER_CONFIG), parsed_options(PER_FRAME_HOPPER_CONFIG)
  dataset = train_dataset(opt)

  assert opt.clip_length == dataset['clip_length'] == 40 and dataset['clip_stride'] == 1
  assert set(dataset['exclude_subjects']) == set(subset()['heldout_subjects'])
  assert set(validation_sets(opt)) == {HELDOUT_VALIDATION, TRAINING_VALIDATION}
  for k in SHARED_WITH_THE_TEMPORAL_CELLS:
    assert getattr(opt, k) == getattr(temporal, k), k


# #82 chooses the step budget and the checkpoint and validation frequencies of the Multiface runs from H100 timings
SET_BY_82 = {'Options.max_train_steps': 31_000, 'Options.save_freq': 1_500, 'Options.eval_freq': 3_000}


@pytest.fixture
def hopper_config_with_82s_choices(tmp_path, monkeypatch):
  """A copy of the configs in which the temporal Hopper config sets SET_BY_82, parsed from there."""
  import shutil
  shutil.copytree('configs', tmp_path / 'configs')
  (tmp_path / 'assets').symlink_to(Path('assets').resolve())
  with open(tmp_path / HOPPER_CONFIG, 'a') as f:
    f.write(''.join(f'\n{k} = {v}' for k, v in SET_BY_82.items()) + '\n')
  monkeypatch.chdir(tmp_path)


@pytest.mark.parametrize('config', [PER_FRAME_HOPPER_CONFIG, PER_FRAME_HOPPER_TEMPORAL_LOSS_CONFIG],
                         ids=['loss-off', 'loss-on'])
def test_a_step_budget_and_frequencies_set_on_the_temporal_hopper_config_apply_to_both_attention_off_cells(
    hopper_config_with_82s_choices, config):
  opt = parsed_options(config)

  assert (opt.max_train_steps, opt.save_freq, opt.eval_freq) == tuple(SET_BY_82.values())


def test_the_attention_off_cell_with_the_trajectory_loss_adds_the_temporal_cells_30_fps_weight_and_nothing_else():
  per_frame, opt, temporal_loss = (parsed_options(PER_FRAME_HOPPER_CONFIG),
                                   parsed_options(PER_FRAME_HOPPER_TEMPORAL_LOSS_CONFIG),
                                   parsed_options(HOPPER_TEMPORAL_LOSS_CONFIG))

  assert opt.temporal_loss_weight == 2.5e-3 and opt.temporal_loss_rgb_weight == 1000.  # temporal_loss_multiface.gin
  assert (opt.temporal_loss_weight, opt.temporal_loss_rgb_weight) == (
      temporal_loss.temporal_loss_weight, temporal_loss.temporal_loss_rgb_weight)
  for k in ('temporal', 'train_offset_head_only', 'fine_tune', 'optimizer') + SHARED_WITH_THE_TEMPORAL_CELLS:
    assert getattr(opt, k) == getattr(per_frame, k), k
  for k in SHARED_WITH_THE_TEMPORAL_CELLS:
    assert getattr(opt, k) == getattr(temporal_loss, k), k
  assert opt.base_folder not in (per_frame.base_folder, temporal_loss.base_folder)
