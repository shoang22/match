"""Flicker against LPIPS (#84): the texture filter's sweep over sigma as points, per sequence and averaged.

Run: conda run -n match python -m pytest -q tests/test_flicker_lpips.py
"""
import json

import pytest

from match.sequence_eval.flicker_lpips import main, mean_over_sequences, run_point


def metrics(subject='8870559', sigma=None, lpips=(0.33, 0.35), flicker=0.020, aligned=0.012):
    """A metrics.json as eval_sequence writes it, with two held-out cameras."""
    image = lambda value: {'psnr': {'mean': 13.0}, 'ssim': {'mean': 0.64}, 'lpips': {'mean': value}}
    out = {
        'subject': subject,
        'segments': ['SEN_a_good_morrow_to_you_my_boy'],
        'frames': ['000003', '000006', '000009'],
        'heldout_cameras': ['400016', '400028'],
        'summary': {'400016': image(lpips[0]), '400028': image(lpips[1])},
        'temporal': {'summary': {
            'prediction': {'raw_flicker': {'mean': flicker}, 'flow_aligned_error': {'mean': aligned}},
            'real': {'raw_flicker': {'mean': 0.010}, 'flow_aligned_error': {'mean': 0.008}}}},
    }
    if sigma is not None:
        out['texture_filter'] = {'sigma': sigma, 'radius_frames': int(4 * sigma + 0.5), 'filtered': ['xyz']}
    return out


def test_a_point_has_the_runs_sigma_heldout_lpips_and_flicker_next_to_the_real_footages():
    point = run_point(metrics(sigma=2.0))

    assert point['sequence'] == '8870559 SEN_a_good_morrow_to_you_my_boy'
    assert point['sigma'] == 2.0
    assert point['lpips'] == pytest.approx(0.34)
    assert (point['raw_flicker'], point['real_raw_flicker']) == (0.020, 0.010)
    assert (point['flow_aligned_error'], point['real_flow_aligned_error']) == (0.012, 0.008)


def test_plain_per_frame_match_is_the_curves_sigma_0_end():
    assert run_point(metrics())['sigma'] == 0.0


def test_the_mean_averages_each_sigma_over_the_sequences_that_all_have_it():
    points = [run_point(m) for m in [
        metrics('8870559', None, lpips=(0.30, 0.30), flicker=0.020),
        metrics('5372021', None, lpips=(0.40, 0.40), flicker=0.010),
        metrics('8870559', 2.0, lpips=(0.32, 0.32), flicker=0.010),
        metrics('5372021', 2.0, lpips=(0.42, 0.42), flicker=0.006),
        metrics('8870559', 4.0),  # 5372021 has no sigma 4 run
    ]]

    mean = mean_over_sequences(points)

    assert [p['sigma'] for p in mean] == [0.0, 2.0]
    assert mean[0]['sequence'] == 'mean of 2 sequences'
    assert mean[1]['lpips'] == pytest.approx(0.37)
    assert mean[1]['raw_flicker'] == pytest.approx(0.008)
    assert mean[1]['real_raw_flicker'] == pytest.approx(0.010)


def test_the_command_line_writes_the_points_and_the_plot(tmp_path):
    runs = []
    for subject in ['8870559', '5372021']:
        for sigma in [None, 1.0, 4.0]:
            run = tmp_path / f'{subject}_{sigma}'
            run.mkdir()
            flicker = 0.02 / (1 + (sigma or 0))
            (run / 'metrics.json').write_text(json.dumps(metrics(subject, sigma, flicker=flicker)))
            runs.append(str(run))

    main(['--out', str(tmp_path / 'sweep'), *runs])

    points = json.loads((tmp_path / 'sweep.json').read_text())
    assert len(points['runs']) == 6 and len(points['mean']) == 3
    assert (tmp_path / 'sweep.png').stat().st_size > 0
