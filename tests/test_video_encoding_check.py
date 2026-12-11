"""The video-encoding check the Hopper eval job runs before its GPU work (#79).

Job 4353589 spent 8-12 GPU-minutes per sequence and then failed encoding grid.mp4 on the GPU node. The check encodes
two frames the way the eval does (match.sequence_eval.outputs.GridVideoWriter) and fails with ffmpeg's own message.
"""
import os
import subprocess
import sys
from pathlib import Path

CHECK = Path(__file__).resolve().parents[1] / 'scripts/hopper/check_video_encoding.py'
REPO = CHECK.parents[2]


def run_check(tmp_path, path_prefix=None, pythonpath=None):
    env = {**os.environ, 'PYTHONPATH': f'{pythonpath}:{REPO}' if pythonpath else str(REPO), 'TMPDIR': str(tmp_path)}
    if path_prefix:
        env['PATH'] = f'{path_prefix}:{env["PATH"]}'
    return subprocess.run([sys.executable, str(CHECK)], cwd=REPO, env=env, capture_output=True, text=True)


def test_the_check_passes_and_names_the_ffmpeg_it_used_where_ffmpeg_encodes_the_evals_videos(tmp_path):
    result = run_check(tmp_path)

    assert result.returncode == 0, result.stderr
    assert 'ffmpeg' in result.stdout and 'encodes' in result.stdout


def failing_ffmpeg(tmp_path):
    fake_bin = tmp_path / 'bin'
    fake_bin.mkdir()
    (fake_bin / 'ffmpeg').write_text('#!/bin/sh\necho "Unknown encoder libx264" >&2\nexit 1\n')
    (fake_bin / 'ffmpeg').chmod(0o755)
    return fake_bin


def test_where_ffmpeg_cannot_encode_the_check_passes_with_opencvs_own_ffmpeg_and_prints_ffmpegs_message(tmp_path):
    result = run_check(tmp_path, path_prefix=failing_ffmpeg(tmp_path))

    assert result.returncode == 0, result.stderr
    assert 'OpenCV' in result.stdout and 'encodes' in result.stdout
    assert 'Unknown encoder libx264' in result.stderr


def test_the_check_fails_with_both_messages_where_neither_encoder_works(tmp_path):
    # OpenCV's writer broken at interpreter start-up, through a sitecustomize module
    site = tmp_path / 'site'
    site.mkdir()
    (site / 'sitecustomize.py').write_text(
        'import cv2\n'
        'class Unopened:\n'
        '    def __init__(self, *args): pass\n'
        '    def isOpened(self): return False\n'
        'cv2.VideoWriter = Unopened\n')

    result = run_check(tmp_path, path_prefix=failing_ffmpeg(tmp_path), pythonpath=site)

    assert result.returncode != 0
    assert 'Unknown encoder libx264' in result.stderr and 'OpenCV' in result.stderr
