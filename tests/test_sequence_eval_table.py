"""The table that compares sequence evaluation runs (#79): one row per run's metrics.json.

Run: conda run -n match python -m pytest -q tests/test_sequence_eval_table.py
"""
import json

import pytest

from match.sequence_eval.table import markdown_table, run_row


def image_summary(psnr, ssim, lpips):
    return {'psnr': {'mean': psnr, 'worst_frames': []}, 'ssim': {'mean': ssim, 'worst_frames': []},
            'lpips': {'mean': lpips, 'worst_frames': []}}


def metrics(**sections):
    """A metrics.json of a run on 3 frames with two held-out cameras, as eval_sequence writes it."""
    base = {
        'model': {'path': 'assets/pretrained_models/match/uv_res_1024', 'checkpoint': 860000},
        'subject': '8870559',
        'segments': ['SEN_a_good_morrow_to_you_my_boy'],
        'frames': ['000003', '000006', '000009'],
        'heldout_cameras': ['400016', '400028'],
        'summary': {'400016': image_summary(13.0, 0.64, 0.33), '400028': image_summary(12.0, 0.62, 0.35)},
        'temporal': {'summary': {
            'prediction': {'raw_flicker': {'mean': 0.020}, 'flow_aligned_error': {'mean': 0.012}},
            'real': {'raw_flicker': {'mean': 0.024}, 'flow_aligned_error': {'mean': 0.011}}}},
        'jitter': {'units': 'mm', 'summary': {'final': {'mean': 3.5}, 'tempeh': {'mean': 3.0}}},
        'correspondence_error': {'units': 'mm', 'summary': {'skin': {'mean': 4.25}, 'eyes': {'mean': 6.0}},
                                 'motion': {'summary': {'skin': {'median_mm': 0.31}}}},
        'resources': {'gpu': 'NVIDIA A100-SXM4-40GB', 'wall_time_s': 600.0, 'timed_s': {'frames': 420.0},
                      'peak_allocated_gib': 15.25, 'peak_reserved_gib': 17.0},
    }
    base.update(sections)
    return base


def test_a_row_averages_image_quality_over_the_heldout_cameras():
    row = run_row(metrics())

    assert row['PSNR'] == pytest.approx(12.5)
    assert row['SSIM'] == pytest.approx(0.63)
    assert row['LPIPS'] == pytest.approx(0.34)


def test_a_row_has_the_sequence_flicker_jitter_correspondence_error_and_cost():
    row = run_row(metrics())

    assert row['sequence'] == '8870559 SEN_a_good_morrow_to_you_my_boy'
    assert row['frames'] == 3
    assert row['raw flicker (real)'] == (0.020, 0.024)
    assert row['flow-aligned error (real)'] == (0.012, 0.011)
    assert row['jitter mm'] == 3.5
    assert row['correspondence error, skin mm'] == 4.25
    assert row['its motion error, skin mm'] == 0.31
    assert row['wall time min'] == pytest.approx(10.0)
    assert row['peak GPU GiB'] == 15.25


def test_a_row_averages_coverage_over_the_heldout_cameras():
    def camera(uncovered, psnr_covered):
        return {'uncovered': {'mean': uncovered}, 'psnr_covered': {'mean': psnr_covered}}
    coverage = {'summary': {'400016': camera(0.05, 23.0), '400028': camera(0.07, 24.0)}, 'unscored_views': []}

    row = run_row(metrics(coverage=coverage))

    assert row['uncovered'] == pytest.approx(0.06)
    assert row['PSNR covered'] == pytest.approx(23.5)
    assert run_row(metrics())['uncovered'] is None  # older code


def test_a_row_counts_the_heldout_views_that_could_not_be_scored():
    unscored = [{'frame': '000009', 'camera': '400016', 'reason': 'the mask has no foreground pixels'}]

    assert run_row(metrics(unscored_views=unscored))['unscored views'] == 1
    assert run_row(metrics(unscored_views=[]))['unscored views'] == 0
    assert run_row(metrics())['unscored views'] is None  # older code


def test_a_row_counts_the_frames_with_a_blank_input_view():
    blank = {'frames': 3, 'frames_with_blank_inputs': 2, 'inputs': {'000006': ['400293'], '000009': ['400293']},
             'heldout': {}}

    assert run_row(metrics(blank_views=blank))['frames with blank inputs'] == 2
    assert run_row(metrics())['frames with blank inputs'] is None  # older code


def test_a_run_without_registered_meshes_or_resources_leaves_those_cells_empty():
    row = run_row(metrics(correspondence_error='not computed: no registered meshes on disk', resources=None))

    assert row['correspondence error, skin mm'] is None
    assert row['wall time min'] is None and row['peak GPU GiB'] is None


def test_the_table_has_a_header_and_a_row_per_run_with_empty_cells_for_missing_values():
    rows = [run_row(metrics()), run_row(metrics(subject='5372021', correspondence_error='not computed: x'))]

    lines = markdown_table(rows).splitlines()

    assert len(lines) == 4
    assert lines[0].startswith('| sequence | frames | texture filter sigma | PSNR | SSIM | LPIPS |')
    assert lines[1].startswith('|---|')
    cells = [c.strip() for c in lines[2].strip('|').split('|')]
    assert cells[:6] == ['8870559 SEN_a_good_morrow_to_you_my_boy', '3', '', '12.50', '0.630', '0.340']
    assert '0.0200 (0.0240)' in cells
    assert '4.25' in cells
    assert '4.25' not in [c.strip() for c in lines[3].strip('|').split('|')]


def test_the_command_line_prints_the_table_of_the_given_run_folders(tmp_path, capsys):
    from match.sequence_eval.table import main
    for name in ['a', 'b']:
        (tmp_path / name).mkdir()
        (tmp_path / name / 'metrics.json').write_text(json.dumps(metrics()))

    main([str(tmp_path / 'a'), str(tmp_path / 'b')])

    assert len(capsys.readouterr().out.strip().splitlines()) == 4


def test_a_row_names_the_texture_filter_sigma_of_a_filtered_run():
    texture_filter = {'sigma': 2.0, 'radius_frames': 8, 'filtered': ['xyz', 'rgb', 'scale', 'opacity', 'rotation']}

    assert run_row(metrics(texture_filter=texture_filter))['texture filter sigma'] == 2.0
    assert run_row(metrics())['texture filter sigma'] is None  # plain per-frame MATCH
