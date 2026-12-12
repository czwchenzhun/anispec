# -*- coding: utf-8 -*-
"""Recompute the printed tables of the submission manuscript from the bundled
raw long tables and bundled result JSON.

Only reads outputs/ and the submission manuscript; does not run fits or
modify the manuscript. Tables verified: tab:sparse_map, tab:sparse_n,
tab:dem_morph, tab:A:synth, tab:A:alpha, tab:A:tensor, plus the eight
spatial-field NPZ files. Win counts, rank correlations and the
clean-protocol cross-check are verified as separate items; both win-count
conventions are reported. Exit code 0 means every value matches cell by
cell. The report is written to
outputs/stage3/verify_results.json / .md.
"""
from __future__ import annotations

import csv
import io
import json
import os
import re
import sys
import statistics as st
from collections import defaultdict

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
# Numerical contract: the six printed tables only. The full manuscript text is
# submitted through the editorial system and is not part of this public repository.
TEX = os.path.join(ROOT, 'manuscript', 'tables_contract.tex')
OUT = os.path.join(ROOT, 'outputs')
sys.path.insert(0, os.path.join(ROOT, 'scripts', 'stage3'))
from lag_effective import dem_lag_ranges  # noqa: E402


def clean(s):
    s = s.strip()
    s = re.sub(r'\\textbf\{([^{}]*)\}', r'\1', s)
    s = re.sub(r'\\emph\{([^{}]*)\}', r'\1', s)
    s = re.sub(r'\\num\{([^{}]*)\}', r'\1', s)
    s = re.sub(r'\\si\{([^{}]*)\}', r'\1', s)
    s = re.sub(r'\\numrange\{([^{}]*)\}\{([^{}]*)\}', r'\1--\2', s)
    return (s.replace('\\%', '').replace('\\,', ' ')
             .replace('\\_', '_').replace('$', '').strip())


def num(s):
    m = re.search(r'[-+]?\d+(?:\.\d+)?', clean(s))
    return float(m.group(0)) if m else None


def table_rows(label):
    with io.open(TEX, encoding='utf-8') as fh:
        text = fh.read()
    pos = text.index('\\label{%s}' % label)
    start = text.index('\\begin{tabular}', pos)
    end = text.index('\\end{tabular}', start)
    # \midrule / \cmidrule are often in the same chunk as the first following
    # data row; strip the rule commands first, otherwise that data row is
    # dropped together with the rule.
    body = text[start:end].replace('\\midrule', '\\\\')
    body = re.sub(r'\\cmidrule\([^)]*\)\{[^}]*\}', '', body)
    body = re.sub(r'\\(?:top|bottom)rule', '', body)
    rows = []
    for chunk in body.split('\\\\'):
        if '\\multicolumn' in chunk:
            continue
        chunk = chunk.strip()
        if not chunk or (chunk.startswith('{') and '&' not in chunk):
            continue
        cells = [clean(c) for c in chunk.split('&')]
        if cells and cells[0]:
            rows.append(cells)
    return rows


def csv_rows(rel):
    with io.open(os.path.join(OUT, rel), encoding='utf-8') as fh:
        return list(csv.DictReader(fh))


def jload(rel):
    with io.open(os.path.join(OUT, rel), encoding='utf-8') as fh:
        return json.load(fh)


class Audit:
    def __init__(self):
        self.rows = []

    def check(self, table, name, printed, expected, tol, unit=''):
        ok = (printed is not None and expected is not None and
              abs(printed - expected) <= tol)
        self.rows.append(dict(table=table, item=name, printed=printed,
                              expected=expected, tol=tol, unit=unit,
                              ok=bool(ok)))
        return ok


A = Audit()

# Appendix table tab:A:synth: per-case means and 45-task win counts for the
# four families under standard synth calibration
mods = ['Mat', 'Mats', 'IsoS', 'AniS']
case_map = {'S1': 'S1_ellipse', 'S2': 'S2_matern', 'S3': 'S3_cross',
            'S4': 'S4_twist', 'S5': 'S5_ring', 'S6': 'S6_star3',
            'S7': 'S7_ahole', 'S8': 'S8_dhole', 'S9': 'S9_hole150'}
raw = csv_rows('stage1/synth/raw_all.csv')
agg = defaultdict(list)
for x in raw:
    if x['model'] in mods and x['alpha'] == '1.0':
        case = re.sub(r'_s\d+$', '', x['case'])
        agg[(case, x['model'])].append((float(x['eps_gamma_ref']),
                                        float(x['rmse_eval'])))
for r in [r for r in table_rows('tab:A:synth') if r[0].split()[0] in case_map]:
    case = case_map[r[0].split()[0]]
    for j, m in enumerate(mods):
        vals = agg[(case, m)]
        A.check('tab:A:synth', '%s %s eps' % (r[0], m), num(r[1 + j]),
                st.mean(v[0] for v in vals), 5e-5)
        A.check('tab:A:synth', '%s %s rmse' % (r[0], m), num(r[5 + j]),
                st.mean(v[1] for v in vals), 5e-5)
# Win counts are recomputed under both conventions: the manuscript averages
# the three splits within each (structure, field seed) task before comparing
# (45 tasks), while a (case, split) count treats all 135 records separately.
by_task = defaultdict(dict)
for x in raw:
    if x['model'] in mods and x['alpha'] == '1.0':
        by_task[(x['case'], x['split'])][x['model']] = float(x['eps_gamma_ref'])
wins_split = defaultdict(int)
for task in by_task.values():
    wins_split[min(mods, key=lambda m: task[m])] += 1

by_field = defaultdict(list)
for (case, split), values in by_task.items():
    for m, v in values.items():
        by_field[(case, m)].append(v)
wins_task = defaultdict(int)
for case in sorted({k[0] for k in by_field}):
    means = {m: st.mean(by_field[(case, m)]) for m in mods}
    wins_task[min(mods, key=lambda m: means[m])] += 1

wins_rows = [r for r in table_rows('tab:A:synth')
             if r[0].startswith('Wins in')]
if len(wins_rows) != 1:
    raise SystemExit('cannot locate the Wins row in tab:A:synth')
for j, m in enumerate(mods):
    A.check('tab:A:synth', 'eps wins %s' % m,
            num(wins_rows[0][1 + j]), wins_task[m], 0)
WIN_COUNTS = {'45_tasks': dict(wins_task),
              '135_case_split_records': dict(wins_split)}

# Appendix table tab:A:alpha: seven alpha levels for two fields
raw = csv_rows('stage1/alpha/raw_alpha.csv')
for r in [r for r in table_rows('tab:A:alpha') if r[0] in ('D1_loess', 'S3_cross')]:
    alpha = float(r[1])
    rec = [x for x in raw if x['case'] == r[0] and
           abs(float(x['alpha']) - alpha) < 1e-12][0]
    for col, key in ((2, 'loss_wls'), (3, 'eps_gamma_emp'),
                     (4, 'loocv_rmse'), (5, 'rmse_eval'), (6, 'tau2')):
        A.check('tab:A:alpha', '%s a%.1f %s' % (r[0], alpha, key),
                num(r[col]), float(rec[key]), 5e-5)

# Main-text table tab:sparse_n: dem_size four-window means (the nine-level
# appendix table has been merged into the main text)
raw = csv_rows('stage1/dem_size/raw_size.csv')
mods8 = ['Mat', 'Mat_prime', 'Mats', 'Mats_prime', 'IsoS', 'IsoS_prime',
         'AniS', 'AniS_prime']
agg8 = defaultdict(list)
for x in raw:
    agg8[(int(x['n']), x['model'])].append(float(x['rmse_eval']))
rows_n = [r for r in table_rows('tab:sparse_n') if re.fullmatch(r'\d+', r[0])]
lag_ranges = dem_lag_ranges([int(r[0]) for r in rows_n])
for r in rows_n:
    n = int(r[0])
    # The second column is the range of effective lag-vector counts (min--max
    # across four windows), recomputed on the fly from masks.
    lag = [float(x) for x in re.findall(r'\d+', r[1])]
    A.check('tab:sparse_n', 'n=%d effective lag lower bound' % n,
            lag[0], float(lag_ranges[n][0]), 0)
    A.check('tab:sparse_n', 'n=%d effective lag upper bound' % n,
            lag[1], float(lag_ranges[n][1]), 0)
    # Columns 3-10 are RMSE for the eight models; columns 11-14 are
    # joint-calibration gains.
    printed = [num(r[2 + j]) for j in range(8)]
    for j, m in enumerate(mods8):
        A.check('tab:sparse_n', 'n=%d %s' % (n, m),
                printed[j], st.mean(agg8[(n, m)]), 5e-4)
    for j, (a, b) in enumerate(((0, 1), (2, 3), (4, 5), (6, 7))):
        A.check('tab:sparse_n', 'n=%d delta %s' % (n, mods8[a]),
                num(r[10 + j]), 100 * (printed[a] - printed[b]) / printed[a],
                0.05, '%')

# Main-text table tab:sparse_map: source of truth for the four-window
# spatialization summary
summary = jload('stage2/spatial/stage2_spatial_windows.json')
sites = ['D1_loess', 'D2_qilian', 'D3_nemount', 'D4_shills']
rows = [r for r in table_rows('tab:sparse_map')
        if r[0].startswith(('D1', 'D2', 'D3', 'D4'))][:8]
for i, r in enumerate(rows):
    group = 'sparse' if i < 4 else 'dense'
    site = sites[i if i < 4 else i - 4]
    met = summary[site][group]['metrics']
    for j, m in enumerate(('Mat', 'Mats', 'IsoS', 'AniS')):
        A.check('tab:sparse_map', '%s %s %s rmse' % (group, site, m),
                num(r[1 + j]), met[m]['rmse'], 5e-5)
        A.check('tab:sparse_map', '%s %s %s var' % (group, site, m),
                num(r[5 + j]), met[m]['krig_var_mean'], 5e-4)

# Main-text table tab:dem_morph: line-by-line output of both settings from
# check_dem_morphology_density.py (the upper half of the same table is the
# sparse 64-point setting, the lower half the dense ~25% grid-point setting)
txt = io.open(os.path.join(OUT, 'stage3', '_dem_morphology_density_check.txt'),
              encoding='utf-8').read()
src = {}
# These markers must match the headings written by check_dem_morphology_density.py.
for g in ('sparse', 'dense'):
    sec = txt.split('== 7. Main-text table rows -- %s ==' % g)[1].split(
        '== %s: grouped win counts and median paired improvement' % g)[0]
    for line in sec.splitlines():
        if line.strip().startswith('M') and '&' in line:
            cells = [c.strip() for c in line.strip().strip('\\').split('&')]
            src[(g, cells[0].split('_')[0])] = cells
for r in [r for r in table_rows('tab:dem_morph') if r[0].startswith('M')]:
    key = r[0].split()[0]
    g = 'sparse' if num(r[1]) == 64 else 'dense'
    s = src[(g, key)]
    A.check('tab:dem_morph', '%s %s A' % (g, key), num(r[2]), float(s[2]), 5e-4)
    A.check('tab:dem_morph', '%s %s relief' % (g, key),
            num(r[3]), round(float(s[3])), 0.6)
    for j in range(4):
        label = ('AniS', 'Mat', 'Mats', 'IsoS')[j]
        A.check('tab:dem_morph', '%s %s %s rmse' % (g, key, label),
                num(r[4 + j]), float(s[4 + j]), 5e-5)
        label = ('Mat', 'Mats', 'IsoS', 'const')[j]
        A.check('tab:dem_morph', '%s %s delta %s' % (g, key, label),
                num(r[8 + j]), float(s[8 + j]), 0.05, '%')

# Figures must exist (PNG content is generated by the corresponding stage2 scripts)
for name in ('fig01_workflow.png', 'fig04_synthetic_results.png',
             'fig_spatial.png', 'fig17_dem_morph.png',
             'fig03_synthetic_cases.png', 'fig05_hole_effect.png',
             'fig09_ablation.png'):
    A.check('figures', name,
            1 if os.path.exists(os.path.join(ROOT, 'manuscript', 'figs', name)) else 0,
            1, 0)

# Appendix table tab:A:tensor: per-window structure-tensor ratios from the
# bundled spatial fields, produced by check_structure_tensor.py.
tensor = jload('stage3/structure_tensor.json')
tmap = {(t['group'], t['window']): t for t in tensor}
for r in table_rows('tab:A:tensor'):
    if len(r) < 7:
        continue
    group = 'sparse' if num(r[0]) == 64 else 'dense'
    t = tmap.get((group, r[1]))
    if t is None:
        continue
    for j, key in enumerate(('truth', 'Mat', 'Mats', 'IsoS', 'AniS')):
        A.check('tab:A:tensor', '%s %s %s' % (group, r[1], key),
                num(r[2 + j]), t[key], 0.005)

# Rank-correlation diagnostics are recomputed here from the bundled density
# results, independently of the generator script, and checked against its
# output file so the numbers quoted in the text have a verified source.
from scipy.stats import spearmanr  # noqa: E402

corr = jload('stage3/dem_correlations.json')
dens = {(r['case'], r['group'], r['model']): r
        for r in jload('stage3/dem_morphology_density.json')}
sites = jload('stage3/dem_morphology_sites.json')


def _paired(case, group, model):
    a = dens[(case, group, 'AniS')]['rmse_eval']
    b = (dens[(case, group, 'AniS')]['rmse_const'] if model == 'const'
         else dens[(case, group, model)]['rmse_eval'])
    return 100.0 * (a - b) / b


def _check_rho_p(label, descriptor, change, group, got):
    x = [s[descriptor] for s in sites]
    y = [_paired(s['name'], group, change) for s in sites]
    rho, pv = spearmanr(x, y)
    A.check('dem_correlations', '%s rho' % label, got['rho'], float(rho), 1e-9)
    A.check('dem_correlations', '%s p' % label, got['p'], float(pv), 1e-9)


for group, descriptor, change in (('sparse', 'relief_m', 'const'),
                                  ('dense', 'A_var_mid', 'Mat')):
    _check_rho_p('%s %s vs %s' % (group, descriptor, change),
                 descriptor, change, group,
                 corr['correlations'][group]['%s_vs_%s' % (descriptor, change)])
for panel, got in sorted(corr['figure_annotations'].items()):
    _check_rho_p('fig:dem_morph (%s)' % panel, 'A_var_mid',
                 got['change'], 'sparse', got)

cp = corr['clean_protocol']
size_rows = [x for x in csv_rows('stage1/dem_size/raw_size.csv')
             if int(x['n']) == cp['n'] and x['alpha'] == '1.0']
cp_vals = []
for site in sorted({r['site'] for r in size_rows}):
    a = next(float(r['rmse_eval']) for r in size_rows
             if r['site'] == site and r['model'] == 'AniS')
    b = next(float(r['rmse_eval']) for r in size_rows
             if r['site'] == site and r['model'] == 'Mats')
    cp_vals.append(100.0 * (a - b) / b)
A.check('dem_correlations', 'clean protocol wins',
        cp['wins'], sum(v < 0 for v in cp_vals), 0)
A.check('dem_correlations', 'clean protocol median',
        cp['median'], st.median(cp_vals), 1e-9)

# The eight spatial-field NPZ files and the bundled four-window summary are
# produced by the same Mats fitting run, so recomputing RMSE from each stored
# prediction field must reproduce the printed value cell by cell.
npz_files = {
    ('D1_loess', 'dense'): ('stage2_dense.npz', 'D1__'),
    ('D1_loess', 'sparse'): ('stage2_sparse.npz', 'D1__'),
    ('D2_qilian', 'dense'): ('stage2_dense_D2_qilian.npz', ''),
    ('D2_qilian', 'sparse'): ('stage2_sparse_D2_qilian.npz', ''),
    ('D3_nemount', 'dense'): ('stage2_dense_D3_nemount.npz', ''),
    ('D3_nemount', 'sparse'): ('stage2_sparse_D3_nemount.npz', ''),
    ('D4_shills', 'dense'): ('stage2_dense_D4_shills.npz', ''),
    ('D4_shills', 'sparse'): ('stage2_sparse_D4_shills.npz', ''),
}
for (site, group), (fn, prefix) in sorted(npz_files.items()):
    path = os.path.join(OUT, 'stage2', 'spatial', fn)
    with np.load(path) as d:
        z = d[prefix + 'z'].ravel()
        mask = d[prefix + 'mask'].ravel().astype(bool)
        pred = d[prefix + 'Mats__pred'].ravel()
    recomputed = float(np.sqrt(np.mean((z[~mask] - pred[~mask]) ** 2)))
    bundled = summary[site][group]['metrics']['Mats']['rmse']
    A.check('spatial_npz', '%s %s Mats rmse' % (site, group),
            bundled, recomputed, 5e-5)

bad = [r for r in A.rows if not r['ok']]
tables = sorted(set(r['table'] for r in A.rows))
summary_rows = [dict(table=t,
                     checks=sum(1 for r in A.rows if r['table'] == t),
                     failed=sum(1 for r in bad if r['table'] == t))
                for t in tables]
with io.open(os.path.join(OUT, 'stage3', 'verify_results.json'), 'w',
             encoding='utf-8') as fh:
    json.dump(dict(ok=not bad, tables=summary_rows, failures=bad,
                   win_counts=WIN_COUNTS), fh,
              ensure_ascii=False, indent=1)
with io.open(os.path.join(OUT, 'stage3', 'verify_results.md'), 'w',
             encoding='utf-8') as fh:
    fh.write('# Main-manuscript table verification\n\nResult: **%s** (%d checks, %d failures)\n\n' %
             ('All passed' if not bad else 'Failures found', len(A.rows), len(bad)))
    fh.write('| Item | Checks | Failed |\n|---|---:|---:|\n')
    for r in summary_rows:
        fh.write('| %s | %d | %d |\n' % (r['table'], r['checks'], r['failed']))
    if bad:
        fh.write('\n## Failure details\n\n')
        for r in bad:
            fh.write('- %s / %s: printed %s, recomputed %s\n' %
                     (r['table'], r['item'], r['printed'], r['expected']))
print('Table audit: %d checks, %d failures' % (len(A.rows), len(bad)))
for r in summary_rows:
    print('  %-18s %3d checks, %d failed' %
          (r['table'], r['checks'], r['failed']))
raise SystemExit(1 if bad else 0)
