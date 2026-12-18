"""The Hopper sequence-evaluation jobs (#79), run with stand-ins for conda, the GPU, ffmpeg and torchrun.

scripts/hopper/eval_sequence.sbatch runs eval_sequence from one config. The job files `hop submit` sends (it passes no
arguments) run it for fixed configs: eval_multiface_baseline.sbatch (pretrained per-frame MATCH on the four Multiface
eval sequences, one array task each) and eval_temporal_init_cost.sbatch (temporal MATCH at initialization at the
Hopper clip length on 8870559, block and sliding).

eval_tce049.sbatch runs the TCE049 sequence evals of the no-regression check (#83), one array task per sequence, for
the job files eval_tce049_baseline.sbatch (pretrained per-frame MATCH) and eval_tce049_temporal_init.sbatch (temporal
MATCH at initialization at the Hopper clip length).
"""
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from test_hopper_job import ACTIVATE, executable
from training_configs import parsed_options

pytestmark = pytest.mark.skipif(shutil.which('bash') is None, reason='needs bash')

REPO = Path(__file__).resolve().parents[1]
HOPPER = REPO / 'scripts/hopper'
JOB = HOPPER / 'eval_sequence.sbatch'
BASELINE = HOPPER / 'eval_multiface_baseline.sbatch'
COST = HOPPER / 'eval_temporal_init_cost.sbatch'
TCE049 = HOPPER / 'eval_tce049.sbatch'
TCE049_BASELINE = HOPPER / 'eval_tce049_baseline.sbatch'
TCE049_TEMPORAL = HOPPER / 'eval_tce049_temporal_init.sbatch'
ATTENTION_OFF = HOPPER / 'eval_multiface_2x2_attention_off.sbatch'
HOPPER_TRAINING_CONFIG = 'configs/match/train_temporal_match_multiface_hopper.gin'
EVAL_8870559 = 'configs/match/eval_sequence_multiface_SEN_a_good_morrow.gin'
# the four Multiface eval sequences (tests/test_multiface_sequence_eval.py checks what each evaluates)
MULTIFACE_CONFIGS = sorted(str(p.relative_to(REPO))
                           for p in (REPO / 'configs/match').glob('eval_sequence_multiface_*.gin'))


@pytest.fixture
def run_job(tmp_path):
    """run(job, *args, **env) -> (result, [torchrun's arguments, one list per call], [its PYTORCH_CUDA_ALLOC_CONF])"""
    home, checkout = tmp_path / 'home', tmp_path / 'checkout'
    (home / 'miniforge/bin').mkdir(parents=True)
    (home / 'miniforge/bin/activate').write_text(ACTIVATE)
    executable(home / 'env/bin/torchrun',
               '#!/bin/sh\nprintf "%s\\n" "$@" >> "$HOME/torchrun_args"\necho "--" >> "$HOME/torchrun_args"\n'
               'echo "${PYTORCH_CUDA_ALLOC_CONF:-unset}" >> "$HOME/alloc_conf"\n'
               'echo "${TORCH_EXTENSIONS_DIR:-unset}" > "$HOME/extensions_dir"\n'
               '{ echo "${TMPDIR:-unset}"; [ -d "${TMPDIR:-/nonexistent}" ] && echo exists || echo missing; } > "$HOME/tmpdir"\n'
               # what gsplat finds in its build folder, and a rebuild of it, as ninja does when it judges the build stale
               'cat "${TORCH_EXTENSIONS_DIR:-/nonexistent}/gsplat_cuda/gsplat_cuda.so" > "$HOME/gsplat_seen" 2>/dev/null\n'
               'ls "${TORCH_EXTENSIONS_DIR:-/nonexistent}/gsplat_cuda" > "$HOME/gsplat_files" 2>/dev/null\n'
               'echo rebuilt > "${TORCH_EXTENSIONS_DIR:-/nonexistent}/gsplat_cuda/gsplat_cuda.so" 2>/dev/null; true\n')
    executable(home / 'env/bin/nvidia-smi',
               '#!/bin/sh\ncase "$*" in *compute_cap*) echo 8.0 ;; *) echo "NVIDIA A100-SXM4-80GB" ;; esac\n')
    executable(home / 'env/bin/ffmpeg', '#!/bin/sh\n')
    # the video-encoding check (scripts/hopper/check_video_encoding.py): records its call; passes only with the ffmpeg
    # $VIDEO_CHECK_PASSES_WITH names (the module loaded last, or 'path' for the one on PATH before any module load)
    executable(home / 'env/bin/python',
               '#!/bin/sh\necho "$@" >> "$HOME/python_calls"\n'
               'current=$(tail -n 1 "$HOME/loaded" 2>/dev/null || true)\n'
               '[ "${current:-path}" = "${VIDEO_CHECK_PASSES_WITH:-path}" ] && exit 0\n'
               'echo "check_video_encoding: ffmpeg from ${current:-path} cannot encode the eval videos" >&2\nexit 1\n')
    # Lmod's `module`: records its calls; `module load <m>` fails for the modules in $MODULES_MISSING
    executable(home / 'lmod/bin/module',
               '#!/bin/sh\necho "$@" >> "$HOME/module_calls"\n'
               'case " $MODULES_MISSING " in *" $2 "*) echo "Lmod: unknown module $2" >&2; exit 1 ;; esac\n'
               '[ "$1" = load ] && echo "$2" >> "$HOME/loaded"\nexit 0\n')
    (checkout / 'scripts').mkdir(parents=True)
    (checkout / 'scripts/hopper').symlink_to(HOPPER)

    def run(job, *args, **extra_env):
        env = {'HOME': str(home), 'HOPPER_OUT': str(tmp_path / 'scratch'), 'PATH': f'{home}/lmod/bin:/usr/bin:/bin',
               **extra_env}
        for record in ['torchrun_args', 'alloc_conf', 'python_calls', 'module_calls', 'loaded']:  # from an earlier run
            (home / record).unlink(missing_ok=True)
        result = subprocess.run(['bash', str(job), *args], cwd=checkout, env=env, capture_output=True, text=True)
        calls, args_file = [], home / 'torchrun_args'
        if args_file.exists():
            call = []
            for line in args_file.read_text().splitlines():
                if line == '--':
                    calls.append(call)
                    call = []
                else:
                    call.append(line)
        alloc = home / 'alloc_conf'
        return result, calls, alloc.read_text().splitlines() if alloc.exists() else []

    return run


def gin_args(call):
    """The --gin_configs and --gin_bindings values of one torchrun call."""
    configs = [call[i + 1] for i, a in enumerate(call) if a == '--gin_configs']
    bindings = [call[i + 1] for i, a in enumerate(call) if a == '--gin_bindings']
    return configs, bindings


def sbatch_option(job, name):
    match = re.search(rf'^#SBATCH --{name}=(\S+)', job.read_text(), re.MULTILINE)
    return match and match.group(1)


def test_the_job_runs_eval_sequence_from_the_given_config_with_the_arguments_after_it(run_job):
    result, (call,), _ = run_job(JOB, EVAL_8870559, '--gin_bindings', "OUT_DIR = 'out'")

    assert result.returncode == 0, result.stderr
    assert call[-5:] == ['scripts/match/eval_sequence.py', '--gin_configs', EVAL_8870559,
                         '--gin_bindings', "OUT_DIR = 'out'"]


def test_the_job_refuses_to_run_without_a_config(run_job):
    result, calls, _ = run_job(JOB)

    assert result.returncode != 0
    assert calls == []
    assert 'usage' in result.stderr


def test_the_job_links_data_assets_and_experiments_from_scratch(run_job, tmp_path):
    result, _, _ = run_job(JOB, EVAL_8870559)

    assert result.returncode == 0, result.stderr
    for d in ['data', 'assets', 'experiments']:
        assert (tmp_path / 'checkout' / d).resolve() == tmp_path / 'scratch' / d


def shared_gsplat_build(tmp_path, arch='sm_80'):
    so = tmp_path / f'home/.cache/torch_extensions/{arch}/gsplat_cuda/gsplat_cuda.so'
    so.parent.mkdir(parents=True)
    so.write_text(f'built for {arch}')
    return so


def test_the_job_starts_from_the_shared_gsplat_build_of_its_gpu_architecture(run_job, tmp_path):
    # gsplat compiles its CUDA kernels on first use (~3 min); an A100 build would not load on an H100
    shared_gsplat_build(tmp_path, 'sm_80')
    shared_gsplat_build(tmp_path, 'sm_90')

    result, _, _ = run_job(JOB, EVAL_8870559)

    assert result.returncode == 0, result.stderr
    assert (tmp_path / 'home/gsplat_seen').read_text() == 'built for sm_80'


def test_a_gsplat_rebuild_in_one_job_leaves_the_shared_build_alone(run_job, tmp_path):
    # ninja rebuilt the shared NFS build while other jobs had its library loaded: they died of SIGBUS at exit (4357200,
    # 4357201, 4357199) and a concurrent build stopped at 'Stale file handle' (4357304, #83)
    so = shared_gsplat_build(tmp_path)

    result, _, _ = run_job(JOB, EVAL_8870559)

    assert result.returncode == 0, result.stderr
    assert so.read_text() == 'built for sm_80'
    extensions_dir = Path((tmp_path / 'home/extensions_dir').read_text().strip())
    tmpdir = Path((tmp_path / 'home/tmpdir').read_text().split()[0])
    assert tmpdir in extensions_dir.parents


FFMPEG_MODULES = ['ffmpeg/4.4.1-3l', 'ffmpeg/4.2.2-ey', 'ffmpeg/4.2.2-s3']  # Hopper's, newest first


def test_the_job_checks_that_ffmpeg_encodes_the_videos_before_the_eval(run_job, tmp_path):
    result, calls, _ = run_job(JOB, EVAL_8870559)

    assert result.returncode == 0, result.stderr
    assert (tmp_path / 'home/python_calls').read_text().split() == ['scripts/hopper/check_video_encoding.py']
    assert not (tmp_path / 'home/module_calls').exists()  # the ffmpeg on PATH encodes: no module is loaded
    assert len(calls) == 1


@pytest.mark.parametrize('working', FFMPEG_MODULES)
def test_the_job_loads_hoppers_ffmpeg_modules_in_turn_until_one_encodes_the_videos(run_job, tmp_path, working):
    # job 4353589's ffmpeg failed on dgx001; the login nodes differ in whether /usr/bin/ffmpeg exists
    result, calls, _ = run_job(JOB, EVAL_8870559, VIDEO_CHECK_PASSES_WITH=working)

    assert result.returncode == 0, result.stderr
    tried = FFMPEG_MODULES[:FFMPEG_MODULES.index(working) + 1]
    assert (tmp_path / 'home/module_calls').read_text().splitlines() == [f'load {m}' for m in tried]
    assert len((tmp_path / 'home/python_calls').read_text().splitlines()) == 1 + len(tried)
    assert len(calls) == 1


def test_the_job_skips_an_ffmpeg_module_that_does_not_load(run_job, tmp_path):
    result, calls, _ = run_job(JOB, EVAL_8870559, VIDEO_CHECK_PASSES_WITH='ffmpeg/4.2.2-ey',
                               MODULES_MISSING='ffmpeg/4.4.1-3l')

    assert result.returncode == 0, result.stderr
    assert 'Lmod: unknown module ffmpeg/4.4.1-3l' in result.stderr
    assert len(calls) == 1


def test_the_job_stops_before_the_eval_printing_every_error_when_no_ffmpeg_encodes_the_videos(run_job):
    # job 4353589 found out only after 8-12 GPU-minutes per sequence
    result, calls, _ = run_job(JOB, EVAL_8870559, VIDEO_CHECK_PASSES_WITH='none')

    assert result.returncode != 0
    assert calls == []
    for ffmpeg in ['path', *FFMPEG_MODULES]:
        assert f'ffmpeg from {ffmpeg} cannot encode the eval videos' in result.stderr


def test_the_job_stops_before_the_eval_when_the_ffmpeg_on_path_fails_and_there_is_no_module_command(run_job):
    result, calls, _ = run_job(JOB, EVAL_8870559, VIDEO_CHECK_PASSES_WITH='none', PATH='/usr/bin:/bin')

    assert result.returncode != 0
    assert calls == []
    assert 'ffmpeg from path cannot encode the eval videos' in result.stderr
    assert 'module' in result.stderr


def test_the_job_asks_for_one_80_gb_card(run_job):
    assert sbatch_option(JOB, 'gres') in ('gpu:A100.80gb:1', 'gpu:H100.80gb:1')


def test_the_job_records_the_commit_hop_submitted(run_job):
    result, _, _ = run_job(JOB, EVAL_8870559, HOPPER_SHA='d4071a1b3961')

    assert result.returncode == 0, result.stderr
    assert 'commit d4071a1b3961 on ' in result.stdout


# --- the per-frame baseline on the four Multiface eval sequences ---

def baseline_task(run_job, task):
    result, (call,), alloc = run_job(BASELINE, SLURM_ARRAY_TASK_ID=str(task))
    assert result.returncode == 0, result.stderr
    (config,), bindings = gin_args(call)
    return config, bindings, alloc


def test_the_baseline_job_has_one_array_task_per_multiface_eval_sequence(run_job):
    tasks = sbatch_option(BASELINE, 'array')
    configs = [baseline_task(run_job, task)[0] for task in range(len(MULTIFACE_CONFIGS))]

    assert tasks == f'0-{len(MULTIFACE_CONFIGS) - 1}'
    assert sorted(configs) == sorted(MULTIFACE_CONFIGS)


def test_the_baseline_job_writes_each_sequence_to_its_own_new_folder(run_job):
    out_dirs = set()
    for task in range(len(MULTIFACE_CONFIGS)):
        _, bindings, _ = baseline_task(run_job, task)
        (out_dir,) = [b for b in bindings if b.startswith('OUT_DIR = ')]
        out_dirs.add(out_dir)

    assert len(out_dirs) == len(MULTIFACE_CONFIGS)


def test_the_baseline_job_runs_pretrained_per_frame_match_with_the_allocator_of_the_local_runs(run_job):
    _, bindings, alloc = baseline_task(run_job, 0)

    assert not any(b.startswith(('TEMPORAL', 'MODEL_PATH', 'CKPT')) for b in bindings)  # the configs' own
    assert alloc == ['unset']


def test_the_baseline_job_refuses_an_array_task_it_has_no_sequence_for(run_job):
    result, calls, _ = run_job(BASELINE, SLURM_ARRAY_TASK_ID=str(len(MULTIFACE_CONFIGS)))

    assert result.returncode != 0
    assert calls == []


# --- the cost of evaluating a temporal checkpoint ---

def cost_task(run_job, task):
    result, (call,), alloc = run_job(COST, SLURM_ARRAY_TASK_ID=str(task))
    assert result.returncode == 0, result.stderr
    (config,), bindings = gin_args(call)
    return config, bindings, alloc


def test_the_cost_job_runs_temporal_match_at_the_hopper_clip_length_on_8870559_in_block_and_sliding_mode(run_job):
    clip_length = parsed_options(HOPPER_TRAINING_CONFIG).clip_length
    tasks = [cost_task(run_job, task) for task in (0, 1)]

    assert sbatch_option(COST, 'array') == '0-1'
    modes = set()
    for config, bindings, _ in tasks:
        assert config == EVAL_8870559
        assert 'TEMPORAL = True' in bindings
        assert f'Options.clip_length = {clip_length}' in bindings
        (mode,) = [b for b in bindings if b.startswith('INFERENCE_MODE = ')]
        modes.add(mode)
    assert modes == {"INFERENCE_MODE = 'block'", "INFERENCE_MODE = 'sliding'"}
    assert len({b for _, bindings, _ in tasks for b in bindings if b.startswith('OUT_DIR = ')}) == 2


def test_the_cost_job_runs_on_one_a100_80_gb_card():
    # the H100s are shelved (#79): the eval jobs run on gpuq
    assert (sbatch_option(COST, 'partition'), sbatch_option(COST, 'gres')) == ('gpuq', 'gpu:A100.80gb:1')


def test_the_cost_job_writes_to_folders_no_earlier_submission_used(run_job):
    # 4353590 and 4354391 (cancelled) were submitted with the first, 4356701 (contrib-H100, cancelled) with the
    # second, 4357197 (block wrote every output, then SIGBUS at exit, #83) with the third
    earlier = {f'experiments/match/eval_sequence/ticket79_temporal_init_clip40_{mode}_8870559{suffix}'
               for mode in ('block', 'sliding') for suffix in ('', '_run2', '_a100')}
    out_dirs = set()
    for task in (0, 1):
        _, bindings, _ = cost_task(run_job, task)
        (out_dir,) = [b for b in bindings if b.startswith('OUT_DIR = ')]
        out_dirs.add(out_dir.removeprefix('OUT_DIR = ').strip("'"))

    assert not out_dirs & earlier


# --- the TCE049 sequence evals (#83) ---

EVAL_SEN = 'configs/match/eval_sequence_SEN_a_good_morrow.gin'
EVAL_WINDOW = 'configs/match/eval_sequence_motion_TCE049.gin'
# the 40-frame motion windows (configs/match/eval_sequence_motion_TCE049.gin) and their first frames
WINDOWS = {'EXP_head001': '120842', 'GAZ_g010_400442_5_head_circles': '61406', 'EXP_free_face': '126792',
           'EXP_cheek001': '97149', 'EXP_jaw001': '111971'}
DIAGNOSTICS = ['raft_check', 'raft_check_3d', 'sliding', 'sliding_3d']


def binding(bindings, name):
    values = [b.split(' = ', 1)[1] for b in bindings if b.split(' = ', 1)[0] == name]
    return values[-1] if values else None


def tce049_task(run_job, task, *args, job=TCE049):
    result, (call,), alloc = run_job(job, *args, SLURM_ARRAY_TASK_ID=str(task))
    assert result.returncode == 0, result.stderr
    (config,), bindings = gin_args(call)
    return config, bindings, alloc


def test_the_tce049_job_has_one_array_task_per_tce049_eval_sequence(run_job):
    tasks = [tce049_task(run_job, task, 'out') for task in range(1 + len(WINDOWS))]

    assert sbatch_option(TCE049, 'array') == f'0-{len(WINDOWS)}'
    sen, *windows = tasks
    assert sen[0] == EVAL_SEN
    assert binding(sen[1], 'SEGMENT') is None  # the config's whole SEN_a_good_morrow_to_you_my_boy
    assert {binding(b, 'SEGMENT'): binding(b, 'FIRST_FRAME') for c, b, _ in windows if c == EVAL_WINDOW} == {
        f"'{segment}'": f"'{first}'" for segment, first in WINDOWS.items()}


def test_the_tce049_job_scores_the_windows_without_the_motion_configs_diagnostics(run_job):
    # the motion config turns on the stage-2 sliding diagnostic and the RAFT checks; the no-regression check needs
    # what SEN_a_good_morrow's eval scores
    for task in range(1, 1 + len(WINDOWS)):
        _, bindings, _ = tce049_task(run_job, task, 'out')
        for diagnostic in DIAGNOSTICS:
            assert binding(bindings, f'build_metric_collectors.{diagnostic}') == 'False'


def test_the_tce049_job_writes_each_sequence_to_its_own_folder_under_the_given_one(run_job):
    out_dirs = [binding(tce049_task(run_job, task, 'experiments/x')[1], 'OUT_DIR')
                for task in range(1 + len(WINDOWS))]

    assert out_dirs[0] == "'experiments/x/SEN_a_good_morrow_to_you_my_boy'"
    assert set(out_dirs[1:]) == {f"'experiments/x/{segment}'" for segment in WINDOWS}


def test_the_tce049_job_passes_the_arguments_after_the_folder_to_every_task(run_job):
    for task in (0, 1):
        _, bindings, _ = tce049_task(run_job, task, 'out', '--gin_bindings', 'TEMPORAL = True')
        assert binding(bindings, 'TEMPORAL') == 'True'


def test_the_tce049_job_refuses_an_array_task_it_has_no_sequence_for_and_a_missing_folder(run_job):
    for args, task in [(['out'], 1 + len(WINDOWS)), ([], 0)]:
        result, calls, _ = run_job(TCE049, *args, SLURM_ARRAY_TASK_ID=str(task))
        assert result.returncode != 0
        assert calls == []


def test_the_tce049_baseline_job_runs_pretrained_per_frame_match_on_every_tce049_sequence(run_job):
    tasks = [tce049_task(run_job, task, job=TCE049_BASELINE) for task in range(1 + len(WINDOWS))]

    assert sbatch_option(TCE049_BASELINE, 'array') == f'0-{len(WINDOWS)}'
    out_dirs = {binding(bindings, 'OUT_DIR') for _, bindings, _ in tasks}
    assert len(out_dirs) == 1 + len(WINDOWS)
    for _, bindings, alloc in tasks:
        assert not any(b.startswith(('TEMPORAL', 'MODEL_PATH', 'CKPT', 'Options.clip_length')) for b in bindings)
        assert alloc == ['unset']  # as in the local runs it must reproduce


def test_the_tce049_baseline_job_runs_on_a_whole_a100_40_gb_card():
    # not a MIG slice: MIG has no graphics contexts for the EGL rendering of the coarse-mesh and orbit panels.
    # Per-frame MATCH peaks at 12.7 GiB. The H100s are shelved (#79).
    partition, gres = sbatch_option(TCE049_BASELINE, 'partition'), sbatch_option(TCE049_BASELINE, 'gres')
    assert (partition, gres) == ('gpuq', 'gpu:A100.40gb:1')


def test_the_tce049_temporal_job_runs_temporal_match_at_initialization_at_the_hopper_clip_length(run_job):
    clip_length = parsed_options(HOPPER_TRAINING_CONFIG).clip_length
    config, bindings, alloc = tce049_task(run_job, 0, job=TCE049_TEMPORAL)

    assert config == EVAL_SEN  # 40 frames: one window covers the whole segment
    assert binding(bindings, 'TEMPORAL') == 'True'
    assert binding(bindings, 'Options.clip_length') == str(clip_length)
    assert binding(bindings, 'MODEL_PATH') is None and binding(bindings, 'CKPT') is None  # the per-frame weights
    assert alloc == ['expandable_segments:True']
    out_dir = binding(bindings, 'OUT_DIR')
    assert out_dir.startswith("'experiments/match/eval_sequence/") and 'temporal_init' in out_dir


def test_the_tce049_temporal_job_runs_on_one_a100_80_gb_card():
    partition, gres = sbatch_option(TCE049_TEMPORAL, 'partition'), sbatch_option(TCE049_TEMPORAL, 'gres')
    assert (partition, gres) == ('gpuq', 'gpu:A100.80gb:1')


@pytest.mark.parametrize('job', [COST, TCE049_BASELINE, TCE049_TEMPORAL], ids=lambda j: j.name)
def test_no_eval_job_runs_on_the_shelved_h100s(job):
    assert sbatch_option(job, 'partition') != 'contrib-H100'
    assert 'H100' not in sbatch_option(job, 'gres')


@pytest.mark.parametrize('job, earlier', [
    # 4354540 / 4354541 (cancelled), 4356704 / 4356705 (contrib-H100, cancelled) and 4357198 / 4357201 (A100) were
    # submitted with these
    (TCE049_BASELINE, ['ticket83_baseline_uv_res_1024', 'ticket83_baseline_uv_res_1024_run2',
                       'ticket83_baseline_uv_res_1024_a100']),
    (TCE049_TEMPORAL, ['ticket83_temporal_init_clip40', 'ticket83_temporal_init_clip40_run2',
                       'ticket83_temporal_init_clip40_a100']),
], ids=['baseline', 'temporal'])
def test_the_tce049_jobs_write_to_folders_no_earlier_submission_used(run_job, job, earlier):
    _, bindings, _ = tce049_task(run_job, 0, job=job)
    folder = binding(bindings, 'OUT_DIR').strip("'").rsplit('/', 1)[0]

    assert folder.startswith('experiments/match/eval_sequence/')
    assert folder.removeprefix('experiments/match/eval_sequence/') not in earlier


# --- jobs sharing one checkout (hop submit runs every job of a commit in the same worktree) ---

# ln that loses a race: another job's task makes the link between this task's check and its ln
LOSING_LN = '#!/bin/sh\n/bin/ln "$@" && echo "ln: failed to create symbolic link: File exists" >&2\nexit 1\n'


def test_the_job_runs_when_another_task_links_data_at_the_same_moment(run_job, tmp_path):
    # job 4357197_1 stopped after 6 s at "ln: failed to create symbolic link 'data': File exists"
    executable(tmp_path / 'home/env/bin/ln', LOSING_LN)

    result, calls, _ = run_job(JOB, EVAL_8870559)

    assert result.returncode == 0, result.stderr
    assert len(calls) == 1
    for d in ['data', 'assets', 'experiments']:
        assert (tmp_path / 'checkout' / d).resolve() == tmp_path / 'scratch' / d


def test_the_job_still_refuses_a_data_path_that_is_not_the_link_it_needs(run_job, tmp_path):
    (tmp_path / 'checkout/data').write_text('not a link')

    result, calls, _ = run_job(JOB, EVAL_8870559)

    assert result.returncode != 0
    assert calls == []


def test_each_job_gets_its_own_temp_dir_and_removes_it(run_job, tmp_path):
    # MatchRunner stages the pretrained checkpoint in $TMPDIR/<output folder name>: jobs evaluating the same segment
    # into folders of the same name would share it, on NFS when TMPDIR is there (#83)
    shared = tmp_path / 'shared_tmp'
    shared.mkdir()
    seen = []
    for _ in range(2):
        result, _, _ = run_job(JOB, EVAL_8870559, TMPDIR=str(shared))
        assert result.returncode == 0, result.stderr
        tmpdir, exists = (tmp_path / 'home/tmpdir').read_text().split()
        assert exists == 'exists'
        seen.append(tmpdir)

    assert len(set(seen)) == 2
    assert str(shared) not in seen
    assert not any(Path(t).exists() for t in seen)


def test_the_job_leaves_behind_a_build_lock_another_job_holds_in_the_shared_build(run_job, tmp_path):
    # torch waits for as long as a build folder holds a lock file
    so = shared_gsplat_build(tmp_path)
    (so.parent / 'lock').write_text('')

    result, _, _ = run_job(JOB, EVAL_8870559)

    assert result.returncode == 0, result.stderr
    assert (tmp_path / 'home/gsplat_files').read_text().split() == ['gsplat_cuda.so']
    assert (so.parent / 'lock').exists()


# --- the 2x2's attention-off runs (#86) on the four Multiface eval sequences ---

# the two full runs (4357965, 4357966) and the checkpoint chosen on multiface_val
ATTENTION_OFF_RUNS = ['experiments/match/match_clips_multiface_2x2',
                      'experiments/match/match_clips_multiface_temporal_loss_2x2']
ATTENTION_OFF_CKPT = 3500


def attention_off_task(run_job, task):
    result, (call,), alloc = run_job(ATTENTION_OFF, SLURM_ARRAY_TASK_ID=str(task))
    assert result.returncode == 0, result.stderr
    (config,), bindings = gin_args(call)
    return config, bindings, alloc


def attention_off_tasks():
    return range(len(ATTENTION_OFF_RUNS) * len(MULTIFACE_CONFIGS))


def test_the_attention_off_job_runs_each_runs_chosen_checkpoint_on_every_multiface_eval_sequence(run_job):
    pairs = []
    for task in attention_off_tasks():
        config, bindings, _ = attention_off_task(run_job, task)
        pairs.append((binding(bindings, 'MODEL_PATH').strip("'"), config))
        assert int(binding(bindings, 'CKPT')) == ATTENTION_OFF_CKPT

    assert sbatch_option(ATTENTION_OFF, 'array') == f'0-{len(pairs) - 1}'
    assert sorted(pairs) == sorted((run, config) for run in ATTENTION_OFF_RUNS for config in MULTIFACE_CONFIGS)


def test_the_attention_off_job_evaluates_per_frame_as_the_baseline_does(run_job):
    for task in attention_off_tasks():
        _, bindings, alloc = attention_off_task(run_job, task)
        assert binding(bindings, 'TEMPORAL') in (None, 'False')  # per-frame MATCH: the cells train without attention
        assert binding(bindings, 'INFERENCE_MODE') is None
        assert alloc == ['unset']


def test_the_attention_off_job_writes_each_task_to_its_own_new_folder_named_for_its_run_and_checkpoint(run_job):
    out_dirs = []
    for task in attention_off_tasks():
        _, bindings, _ = attention_off_task(run_job, task)
        out_dir = binding(bindings, 'OUT_DIR').strip("'")
        run = binding(bindings, 'MODEL_PATH').strip("'").rsplit('/', 1)[1]
        assert out_dir.startswith('experiments/match/eval_sequence/')
        assert run in out_dir and f'{ATTENTION_OFF_CKPT:06d}' in out_dir
        assert 'ticket79_baseline' not in out_dir
        out_dirs.append(out_dir)

    assert len(set(out_dirs)) == len(out_dirs)


def test_the_attention_off_job_refuses_an_array_task_it_has_nothing_for(run_job):
    result, calls, _ = run_job(ATTENTION_OFF, SLURM_ARRAY_TASK_ID=str(len(attention_off_tasks())))

    assert result.returncode != 0
    assert calls == []


def test_the_attention_off_job_runs_on_the_baselines_card():
    for option in ('partition', 'gres', 'mem', 'time'):
        assert sbatch_option(ATTENTION_OFF, option) == sbatch_option(BASELINE, option), option


# --- the 2x2's fine-tuned checkpoints: TCE049 no-regression check, and the attention-on loss cell on Multiface ---

TCE049_ATTENTION_OFF = HOPPER / 'eval_tce049_2x2_attention_off.sbatch'
TEMPORAL_LOSS_MULTIFACE = HOPPER / 'eval_multiface_2x2_temporal_loss.sbatch'
TEMPORAL_LOSS_TCE049 = HOPPER / 'eval_tce049_2x2_temporal_loss.sbatch'
TEMPORAL_LOSS_RUN = 'experiments/match/temporal_match_multiface_temporal_loss_2x2'
TEMPORAL_LOSS_CKPT = 1000  # lowest multiface_val loss of 4357964
N_TCE049 = 1 + len(WINDOWS)


def segment_of(bindings):
    return binding(bindings, 'OUT_DIR').strip("'").rsplit('/', 1)[1]


def test_the_tce049_attention_off_job_runs_each_runs_chosen_checkpoint_on_every_tce049_sequence(run_job):
    seen, baseline_sequences = [], [tce049_task(run_job, t, 'out')[:2] for t in range(N_TCE049)]
    for task in range(len(ATTENTION_OFF_RUNS) * N_TCE049):
        config, bindings, alloc = tce049_task(run_job, task, job=TCE049_ATTENTION_OFF)
        run = binding(bindings, 'MODEL_PATH').strip("'")
        assert int(binding(bindings, 'CKPT')) == ATTENTION_OFF_CKPT
        assert binding(bindings, 'TEMPORAL') in (None, 'False') and alloc == ['unset']
        out_dir = binding(bindings, 'OUT_DIR').strip("'")
        assert run.rsplit('/', 1)[1] in out_dir and f'{ATTENTION_OFF_CKPT:06d}' in out_dir and 'tce049' in out_dir
        # the same sequence, with the same window and diagnostics, as eval_tce049.sbatch's task for it
        same = lambda b: {x for x in b if not x.startswith('OUT_DIR = ')}  # all but where it writes
        assert any(config == c and same(b) <= same(bindings) for c, b in baseline_sequences)
        seen.append((run, segment_of(bindings)))

    assert sbatch_option(TCE049_ATTENTION_OFF, 'array') == f'0-{len(seen) - 1}'
    assert len(set(seen)) == len(seen) == len(ATTENTION_OFF_RUNS) * N_TCE049
    for option in ('partition', 'gres', 'mem', 'time'):
        assert sbatch_option(TCE049_ATTENTION_OFF, option) == sbatch_option(TCE049_BASELINE, option), option


def test_the_tce049_attention_off_job_refuses_an_array_task_it_has_nothing_for(run_job):
    result, calls, _ = run_job(TCE049_ATTENTION_OFF, SLURM_ARRAY_TASK_ID=str(len(ATTENTION_OFF_RUNS) * N_TCE049))

    assert result.returncode != 0
    assert calls == []


def temporal_loss_bindings_ok(bindings, alloc):
    assert binding(bindings, 'TEMPORAL') == 'True'
    assert int(binding(bindings, 'Options.clip_length')) == 40  # the run's frame slots
    assert binding(bindings, 'MODEL_PATH').strip("'") == TEMPORAL_LOSS_RUN
    assert int(binding(bindings, 'CKPT')) == TEMPORAL_LOSS_CKPT
    assert binding(bindings, 'INFERENCE_MODE') is None  # sliding, the default for a temporal checkpoint
    assert alloc == ['expandable_segments:True']
    out_dir = binding(bindings, 'OUT_DIR').strip("'")
    assert out_dir.startswith('experiments/match/eval_sequence/')
    assert 'temporal_match_multiface_temporal_loss_2x2' in out_dir and f'{TEMPORAL_LOSS_CKPT:06d}' in out_dir
    return out_dir


def test_the_temporal_loss_multiface_job_runs_its_checkpoint_on_every_multiface_eval_sequence(run_job):
    configs, out_dirs = [], set()
    for task in range(len(MULTIFACE_CONFIGS)):
        result, (call,), alloc = run_job(TEMPORAL_LOSS_MULTIFACE, SLURM_ARRAY_TASK_ID=str(task))
        assert result.returncode == 0, result.stderr
        (config,), bindings = gin_args(call)
        configs.append(config)
        out_dirs.add(temporal_loss_bindings_ok(bindings, alloc))

    assert sbatch_option(TEMPORAL_LOSS_MULTIFACE, 'array') == f'0-{len(MULTIFACE_CONFIGS) - 1}'
    assert sorted(configs) == sorted(MULTIFACE_CONFIGS) and len(out_dirs) == len(configs)
    result, calls, _ = run_job(TEMPORAL_LOSS_MULTIFACE, SLURM_ARRAY_TASK_ID=str(len(MULTIFACE_CONFIGS)))
    assert result.returncode != 0 and calls == []


def test_the_temporal_loss_tce049_job_runs_its_checkpoint_on_every_tce049_sequence(run_job):
    segments = set()
    for task in range(N_TCE049):
        _, bindings, alloc = tce049_task(run_job, task, job=TEMPORAL_LOSS_TCE049)
        out_dir = temporal_loss_bindings_ok(bindings, alloc)
        assert 'tce049' in out_dir
        segments.add(segment_of(bindings))

    assert sbatch_option(TEMPORAL_LOSS_TCE049, 'array') == f'0-{N_TCE049 - 1}'
    assert len(segments) == N_TCE049


@pytest.mark.parametrize('job', [TEMPORAL_LOSS_MULTIFACE, TEMPORAL_LOSS_TCE049], ids=lambda j: j.name)
def test_the_temporal_loss_jobs_run_on_one_a100_80_gb_card(job):
    assert (sbatch_option(job, 'partition'), sbatch_option(job, 'gres')) == ('gpuq', 'gpu:A100.80gb:1')
