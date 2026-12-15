"""One table of the canonical-appearance probe (#95) across takes: per-frame MATCH's score, then the change per frozen
attribute, from each take's metrics.json. Takes without a metrics.json are left out.

Run from the repo root: conda run -n match python scripts/match/probe_canonical_appearance_table.py [out.md]
"""
import json
import sys
from pathlib import Path

ROOT = Path('experiments/match/probe_canonical_appearance')
TAKES = [('8870559', 'multiface_8870559_SEN_a_good_morrow'), ('5372021', 'multiface_5372021_SEN_a_good_morrow'),
         ('002645310', 'multiface_002645310_SEN_a_good_morrow'),
         ('002914589', 'multiface_002914589_SEN_boy_youre_stirrin_early')]
REGIONS = ['mouth_interior', 'eye_openings', 'eyelids', 'other_skin', 'covered']
VARIANTS = ['rgb', 'opacity', 'scale', 'all']
NAMES = {'rgb': 'colour', 'opacity': 'opacity', 'scale': 'scale', 'all': 'all three'}

metrics = {take: json.load(open(ROOT / d / 'metrics.json')) for take, d in TAKES if (ROOT / d / 'metrics.json').exists()}
out = []
for metric, label, fmt in (('psnr', 'PSNR dB', '+.2f'), ('ssim', 'SSIM', '+.3f'), ('lpips_alex', 'LPIPS Alex', '+.3f')):
    out += [f'### {label}', '', '| take | frozen | ' + ' | '.join(r.replace('_', ' ') for r in REGIONS) + ' | JOD |',
            '|---|---|' + '---|' * (len(REGIONS) + 1)]
    for take, m in metrics.items():
        s, jod = m['summary'], m['jod']
        base = ' | '.join(f'{s["per_frame"][r][metric]:{fmt[1:]}}' for r in REGIONS)
        out.append(f'| {take} ({len(m["frames"])} fr) | none | {base} | {jod["vs_real"]["per_frame"]["mean"]:.2f} |')
        for v in VARIANTS:
            cells = ' | '.join(f'{s[v][r]["delta_" + metric]:{fmt}}' for r in REGIONS)
            dj = jod['vs_real'][v]['mean'] - jod['vs_real']['per_frame']['mean']
            out.append(f'| | {NAMES[v]} | {cells} | {dj:+.2f} |')
    out.append('')
out += ['### Attribute std over the take (opacity / colour)', '',
        '| take | ' + ' | '.join(r.replace('_', ' ') for r in REGIONS[:-1]) + ' |', '|---|' + '---|' * (len(REGIONS) - 1)]
for take, m in metrics.items():
    a = m['attribute_variation']
    out.append(f'| {take} | ' + ' | '.join(f'{a[r]["std_opacity"]:.4f} / {a[r]["std_rgb"]:.3f}' for r in REGIONS[:-1])
               + ' |')
out += ['', '### Frames with blank inputs', '']
for take, m in metrics.items():
    out.append(f'- {take}: {len(m["protocol"]["frames_with_blank_inputs"])}')
text = '\n'.join(out) + '\n'
(Path(sys.argv[1]) if len(sys.argv) > 1 else Path('/dev/stdout')).write_text(text)
