# -*- coding: utf-8 -*-
"""Bundled-data verification entry point.

    python reproduce.py                 # data integrity and table recomputation (minutes)
    python reproduce.py --figures      # additionally redraw the manuscript figures
    python reproduce.py --list         # print the full reproduction command sequence

The numerical contract for table verification is manuscript/tables_contract.tex,
which holds only the six printed tables; the full submission manuscript is
provided separately through the editorial system.
The numerical layer runs no fits: it recomputes every aggregate in the six
printed tables from the bundled per-field raw long tables and checks that all
referenced figures exist. `--list` prints the complete, dependency-ordered
command sequence: six group notebooks, four-window spatialization and the
nested-Matérn layer regeneration, two result-file generators, figure
redrawing and table verification. The
fitted long tables and result files are bundled and are the sole source of
truth for the printed numbers. The default run performs only the two
bundled-data checks above; `--list` prints the full dependency-ordered command
sequence without executing it, and `--figures` additionally redraws the
printed figures.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, 'outputs')
LOG = os.path.join(OUT, 'stage3', 'reproduce_logs')
PY = sys.executable

CHECKS = [
    ('bundled DEM inventory', ['data/build_native_from_tiles.py', '--verify']),
    ('independent table recomputation', ['scripts/verify_results.py']),
]

# Each printed figure has exactly one generator; --only targets that entry point.
FIGURES = [
    ('fig:workflow and fig:B:cases',
     ['scripts/stage2/figs_paper.py', '--only', '3,workflow']),
    ('fig:dem_morph',
     ['scripts/stage2/figs_dem.py', '--only', '17']),
    ('fig:spatial',
     ['scripts/stage2/figs_dem.py', '--only', 'fig_spatial']),
    ('fig:synth_results and fig:B:ablation',
     ['scripts/stage2/stage2_figs_summary.py']),
    ('fig:B:hole', ['scripts/stage2/stage2_figs_hole.py']),
]

# The six groups of fitted long tables are bundled in outputs/stage1/; the six
# *_experiments notebooks only recompute aggregates, without refitting. The two
# spatialization steps have a fixed order. Figures are produced by the entry
# points in scripts/stage2/.
EXPERIMENTS = [
    '# 1. Numerical layer: six group notebooks only recompute the bundled long tables',
    'python -m jupyter nbconvert --to notebook --execute --inplace notebooks/synth_experiments.ipynb',
    'python -m jupyter nbconvert --to notebook --execute --inplace notebooks/alpha_experiments.ipynb',
    'python -m jupyter nbconvert --to notebook --execute --inplace notebooks/synth_hole_experiments.ipynb',
    'python -m jupyter nbconvert --to notebook --execute --inplace notebooks/dem_windows_experiments.ipynb',
    'python -m jupyter nbconvert --to notebook --execute --inplace notebooks/dem_size_experiments.ipynb',
    'python -m jupyter nbconvert --to notebook --execute --inplace notebooks/dem_morph_experiments.ipynb',
    '# 2. Spatialization: D1 and D2-D4 pointwise interpolated fields (fixed order)',
    'python scripts/stage2/stage2_spatial_fields.py',
    'python scripts/stage2/stage2_spatial_windows.py',
    '# 2b. Regenerate the nested-Matern fields and metrics for all eight windows',
    'python scripts/stage2/regen_spatial_mats.py',
    '# 3. Morphology section: sparse 64-point / dense 25% protocols (tab:dem_morph)',
    'python scripts/stage3/fit_dem_morphology_density.py',
    'python scripts/stage3/check_dem_morphology_density.py',
    'python scripts/stage3/check_dem_correlations.py',
    'python scripts/stage3/check_structure_tensor.py',
    '# 3b. Generate two result files used by the manuscript',
    '#     (write to .regen/ by default; copy onto the bundled results only after verification)',
    'python scripts/stage3/regen_sample_size_early.py',
    'python scripts/stage3/regen_dem_sample_size_baseline.py',
    '# 4. Manuscript figures: one generator per PNG',
    'python scripts/stage2/figs_paper.py --only 3,workflow',
    'python scripts/stage2/figs_dem.py --only 17',
    'python scripts/stage2/figs_dem.py --only fig_spatial',
    'python scripts/stage2/stage2_figs_summary.py',
    'python scripts/stage2/stage2_figs_hole.py',
    '# 5. Verification',
    'python scripts/verify_results.py',
    'python reproduce.py',
]


def run(steps, tag):
    os.makedirs(LOG, exist_ok=True)
    rows = []
    for name, cmd in steps:
        t0 = time.time()
        p = subprocess.run([PY] + cmd, cwd=ROOT,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        txt = p.stdout.decode('utf-8', 'replace')
        safe = name.replace(' ', '_').replace('/', '_').replace('\\', '_')
        fn = os.path.join(LOG, '%02d_%s.txt' % (len(rows) + 1, safe))
        with io.open(fn, 'w', encoding='utf-8') as fh:
            fh.write('$ ' + ' '.join(['python'] + cmd) + '\n\n' + txt)
        rows.append(dict(step=name, cmd=' '.join(cmd), returncode=p.returncode,
                         seconds=round(time.time() - t0, 1),
                         log=os.path.relpath(fn, ROOT).replace(os.sep, '/'),
                         tail=txt.strip().splitlines()[-1] if txt.strip() else ''))
        print('[%s] %-24s rc=%d  %.1fs' %
              ('OK' if p.returncode == 0 else 'FAIL', name, p.returncode,
               time.time() - t0), flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--figures', action='store_true')
    ap.add_argument('--list', action='store_true')
    a = ap.parse_args()
    if a.list:
        print('\n'.join(EXPERIMENTS))
        return 0
    steps = list(CHECKS) + (FIGURES if a.figures else [])
    rows = run(steps, 'check')
    ok = all(r['returncode'] == 0 for r in rows)
    doc = dict(ok=ok, steps=rows,
               note=('All steps run from the package root. Verification scripts write '
                     'reports under outputs/; --figures overwrites the printed PNGs in '
                     'manuscript/figs/.'))
    with io.open(os.path.join(OUT, 'stage3', 'reproduce_report.json'), 'w',
                 encoding='utf-8') as fh:
        json.dump(doc, fh, ensure_ascii=False, indent=1)
    L = ['# Reproduction report', '', 'Result: **%s** (%d steps, %d failed)' %
         ('all passed' if ok else 'failures present', len(rows),
          sum(1 for r in rows if r['returncode'] != 0)), '',
         '| Step | Command | Exit code | Seconds | Log |', '|---|---|---|---|---|']
    for r in rows:
        L.append('| %s | `%s` | %d | %ss | `%s` |' %
                 (r['step'], r['cmd'], r['returncode'], r['seconds'], r['log']))
    with io.open(os.path.join(OUT, 'stage3', 'reproduce_report.md'), 'w',
                 encoding='utf-8') as fh:
        fh.write('\n'.join(L) + '\n')
    print('\nReport: outputs/stage3/reproduce_report.md')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
