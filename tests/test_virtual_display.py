"""MatchRunner's virtual X display (Xvfb) is optional: training renders nothing through X, and cluster nodes without
Xvfb, such as Hopper's GPU nodes (#73), must still train.

    CUDA_VISIBLE_DEVICES= conda run -n match python -m pytest -q tests/test_virtual_display.py
"""
import shutil

import pytest


def test_without_xvfb_no_virtual_display_is_started(monkeypatch):
  from match import runner
  monkeypatch.setattr(runner.shutil, 'which', lambda name: None)

  assert runner.start_virtual_display() is None


@pytest.mark.skipif(shutil.which('Xvfb') is None, reason='needs Xvfb')
def test_with_xvfb_a_virtual_display_is_started():
  from match import runner

  display = runner.start_virtual_display()
  try:
    assert display is not None and display.is_alive()
  finally:
    display.stop()
