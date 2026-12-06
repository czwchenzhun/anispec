# -*- coding: utf-8 -*-
"""Independent verification of the dual-density comparison in the main manuscript's morphology section.

This corresponds to the eight-window AniS/Mat/Mats/IsoS values in table tab:dem_morph and
  fig:dem_morph in the manuscript.

Data sources
  Input: outputs/stage3/dem_morphology_density.json,
    outputs/stage3/dem_morphology_sites.json;
    output: outputs/stage3/_dem_morphology_density_check.txt.

Running
  python scripts/stage3/check_dem_morphology_density.py
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
ROOT = os.path.join(os.path.dirname(__file__), '..', '..')
OUT = os.path.join(ROOT, 'outputs', 'stage3')

ap = argparse.ArgumentParser()
ap.add_argument('--archive', default=os.path.join(
    OUT, 'dem_morphology_density.json'))
args = ap.parse_args()

BUF = []


def out(*a):
    s = ' '.join(str(x) for x in a)
    BUF.append(s)
    print(s, flush=True)


with open(os.path.join(OUT, 'dem_morphology_sites.json'), encoding='utf-8') as fh:
    SITES = json.load(fh)
with open(args.archive, encoding='utf-8') as fh:
    ROWS = json.load(fh)

by = {(r['case'], r['group'], r['model']): r for r in ROWS}
MODELS = ('AniS', 'Mat', 'Mats', 'IsoS')


def pick(case, group, model):
    return by.get((case, group, model))


for group in ('sparse', 'dense'):
    out('== %s: per-window RMSE (AniS / Mat / Mats / IsoS) ==' % group)
    out('   %-12s %-4s %8s %8s %8s %8s %9s %9s %9s'
        % ('case', 'grp', 'AniS', 'Mat', 'Mats', 'IsoS',
           'dMat(%)', 'dMatS(%)', 'dSB(%)'))
    table_lines = []
    for s in SITES:
        c = s['name']
        v = {m: pick(c, group, m) for m in MODELS}
        if any(v[m] is None for m in MODELS):
            out('   %-12s missing data %s'
                % (c, [m for m in MODELS if v[m] is None]))
            continue
        ds = [100 * (v['AniS']['rmse_eval'] - v[m]['rmse_eval'])
              / v[m]['rmse_eval'] for m in ('Mat', 'Mats', 'IsoS')]
        out('   %-12s %-4s %8.4f %8.4f %8.4f %8.4f %+9.1f %+9.1f %+9.1f'
            % (c, s['group'], v['AniS']['rmse_eval'], v['Mat']['rmse_eval'],
               v['Mats']['rmse_eval'], v['IsoS']['rmse_eval'], *ds))
        table_lines.append(
            '   %-12s & %s & %.3f & %.1f & %.4f & %.4f & %.4f & %.4f '
            '& %+.1f & %+.1f & %+.1f & %+.1f \\\\'
            % (c, s['label'], s['A_var_mid'], s['relief_m'],
               v['AniS']['rmse_eval'], v['Mat']['rmse_eval'],
               v['Mats']['rmse_eval'], v['IsoS']['rmse_eval'], *ds,
               100 * (v['AniS']['rmse_eval'] - v['AniS']['rmse_const'])
               / v['AniS']['rmse_const']))
    out('')
    out('== 7. Main-text table rows -- %s ==' % group)
    for line in table_lines:
        out(line)
    out('')

    out('== %s: grouped win counts and median paired improvement (negative = AniS is more accurate) ==' % group)
    for label, cases in (
            ('all eight', SITES),
            ('clear direction', [s for s in SITES if s['group'] == '\u65b9\u5411\u660e\u663e']),
            ('weak direction', [s for s in SITES if s['group'] == '\u65b9\u5411\u5f31'])):
        for m in ('Mat', 'Mats', 'IsoS'):
            vv = []
            for s in cases:
                sp, b = pick(s['name'], group, 'AniS'), pick(s['name'], group, m)
                if sp and b:
                    vv.append(100 * (sp['rmse_eval'] - b['rmse_eval'])
                              / b['rmse_eval'])
            if not vv:
                continue
            out('   %-6s vs %-5s wins %d/%d median %+7.2f%% (%.1f~%.1f)'
                % (label, m, sum(v < 0 for v in vv), len(vv),
                   float(np.median(vv)), min(vv), max(vv)))
    out('')

out('== Density comparison: same windows and same evaluation criterion, differing only in the number of conditioning points ==')
for s in SITES:
    c = s['name']
    line = []
    for m in MODELS:
        sp, de = pick(c, 'sparse', m), pick(c, 'dense', m)
        if sp is None or de is None:
            continue
        line.append('%s %.4f->%.4f' % (m, sp['rmse_eval'], de['rmse_eval']))
    out('   %-12s %s' % (c, '  '.join(line)))
out('')

with open(os.path.join(OUT, '_dem_morphology_density_check.txt'), 'w',
          encoding='utf-8') as fh:
    fh.write('\n'.join(BUF) + '\n')
print('\nwritten outputs/stage3/_dem_morphology_density_check.txt')
