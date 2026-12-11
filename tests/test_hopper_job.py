"""The one-submission Hopper job script (#73), run with stand-ins for conda, the GPU and torchrun."""
import os
import shutil
import subprocess
from pathlib import Path

import pytest

JOB = Path(__file__).resolve().parents[1] / 'scripts/hopper/train_temporal_match_multiface.sbatch'

# Like Miniforge's bin/activate: sourced without arguments it sees the caller's, and takes at most one (the env name).
ACTIVATE = '''\
if [ $# -gt 1 ]; then echo "ArgumentError: activate does not accept more than one argument" >&2; return 1; fi
conda() { [ "$1 $2" = "activate match" ] && export PATH="$HOME/env/bin:$PATH"; }
if [ "$1" = match ]; then export PATH="$HOME/env/bin:$PATH"; fi
'''


def executable(path, text):
  path.parent.mkdir(parents=True, exist_ok=True)
  path.write_text(text)
  path.chmod(0o755)


@pytest.fixture
def run_job(tmp_path):
  home, checkout = tmp_path / 'home', tmp_path / 'checkout'
  (home / 'miniforge/bin').mkdir(parents=True)
  (home / 'miniforge/bin/activate').write_text(ACTIVATE)
  executable(home / 'env/bin/torchrun', '#!/bin/sh\nprintf "%s\\n" "$@" > "$HOME/torchrun_args"\n')
  executable(home / 'env/bin/nvidia-smi', '#!/bin/sh\necho "NVIDIA A100-SXM4-80GB"\n')
  checkout.mkdir()

  def run(*args, **extra_env):
    env = {'HOME': str(home), 'HOPPER_OUT': str(tmp_path / 'scratch'), 'PATH': '/usr/bin:/bin', **extra_env}
    result = subprocess.run(['bash', str(JOB), *args], cwd=checkout, env=env, capture_output=True, text=True)
    args_file = home / 'torchrun_args'
    return result, args_file.read_text().splitlines() if args_file.exists() else None

  return run


@pytest.mark.skipif(shutil.which('bash') is None, reason='needs bash')
def test_the_job_passes_its_arguments_to_training_in_the_match_env(run_job):
  result, torchrun_args = run_job(
      'configs/match/train_temporal_match_multiface_temporal_loss_hopper.gin', '--gin_bindings', "NAME = 'run'")

  assert result.returncode == 0, result.stderr
  assert torchrun_args[-4:] == [
      '--gin_configs', 'configs/match/train_temporal_match_multiface_temporal_loss_hopper.gin',
      '--gin_bindings', "NAME = 'run'"]


@pytest.mark.skipif(shutil.which('bash') is None, reason='needs bash')
def test_the_job_trains_the_hopper_config_by_default(run_job):
  result, torchrun_args = run_job()

  assert result.returncode == 0, result.stderr
  assert torchrun_args[-2:] == ['--gin_configs', 'configs/match/train_temporal_match_multiface_hopper.gin']


@pytest.mark.skipif(shutil.which('bash') is None, reason='needs bash')
def test_the_job_stops_when_the_env_does_not_activate(run_job, tmp_path):
  (tmp_path / 'home/miniforge/bin/activate').write_text('return 1\n')

  result, torchrun_args = run_job()

  assert result.returncode != 0
  assert torchrun_args is None


@pytest.mark.skipif(shutil.which('bash') is None, reason='needs bash')
def test_the_job_records_the_commit_hop_submitted_where_git_is_missing(run_job):
  # Hopper's GPU nodes have no git; `hop submit` passes the commit it checked out as HOPPER_SHA.
  result, _ = run_job(HOPPER_SHA='d4071a1b3961')

  assert result.returncode == 0, result.stderr
  assert 'commit d4071a1b3961 on ' in result.stdout
  assert 'git' not in result.stderr
