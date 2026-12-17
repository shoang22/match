"""What a sequence evaluation run costs (#79): wall time and peak GPU memory, metrics.json's 'resources' section.

Run: conda run -n match python -m pytest -q tests/test_eval_resources.py (the GPU test needs CUDA and ~1 GiB free).
"""
import pytest
import torch

from match.sequence_eval.outputs import ResourceMeter

GIB = 2 ** 30


class Clock:
    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now


def test_the_run_reports_its_wall_time_and_the_time_of_each_timed_part():
    clock = Clock()
    meter = ResourceMeter(torch.device('cpu'), clock=clock)
    clock.now += 30.0
    with meter.timed('frames'):
        clock.now += 120.5
    clock.now += 9.5

    (resources,) = meter.section().values()

    assert resources['wall_time_s'] == pytest.approx(160.0)
    assert resources['timed_s'] == {'frames': pytest.approx(120.5)}


def test_a_run_on_the_cpu_reports_no_gpu_memory():
    (resources,) = ResourceMeter(torch.device('cpu')).section().values()

    assert resources['gpu'] is None
    assert resources['peak_allocated_gib'] is None and resources['peak_reserved_gib'] is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason='needs CUDA')
def test_the_peak_gpu_memory_counts_tensors_freed_before_the_end_of_the_run_but_not_those_before_it_started():
    device = torch.device('cuda')
    before = torch.empty(2 * GIB, dtype=torch.uint8, device=device)
    del before
    meter = ResourceMeter(device)
    held = torch.empty(GIB, dtype=torch.uint8, device=device)
    del held

    (resources,) = meter.section().values()

    assert 1.0 <= resources['peak_allocated_gib'] < 1.5
    assert resources['peak_reserved_gib'] >= resources['peak_allocated_gib']
    assert resources['gpu'] == torch.cuda.get_device_name(device)
