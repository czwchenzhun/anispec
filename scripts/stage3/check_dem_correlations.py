# -*- coding: utf-8 -*-
"""Rank-correlation diagnostics for the eight-window morphology comparison.

Computes Spearman coefficients and two-sided p-values between the three
morphological descriptors (directional anisotropy index A, relief and
short-range roughness) and the four AniS improvement columns printed in
tab:dem_morph, separately for the sparse and dense conditioning protocols.
It also emits the (rho, p) pairs annotated in fig:dem_morph(i--k), the win
counts against the three comparison families, and the clean-protocol n=64
cross-check from the nine-level size experiment.

Data sources
  Input: outputs/stage3/dem_morphology_density.json,
    outputs/stage3/dem_morphology_sites.json,
    outputs/stage1/dem_size/raw_size.csv;
  output: outputs/stage3/dem_correlations.json,
    outputs/stage3/_dem_correlation_check.txt.

Running
  python scripts/stage3/check_dem_correlations.py
"""
from __future__ import annotations

import csv
import io
import json
import os
import statistics

import numpy as np
from scipy.stats import spearmanr

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
OUT = os.path.join(ROOT, 'outputs', 'stage3')

with io.open(os.path.join(OUT, 'dem_morphology_sites.json'),
             encoding='utf-8') as fh:
    SITES = json.load(fh)
with io.open(os.path.join(OUT, 'dem_morphology_density.json'),
             encoding='utf-8') as fh:
    ROWS = json.load(fh)

by = {(r['case'], r['group'], r['model']): r for r in ROWS}
DESCRIPTORS = ('A_var_mid', 'relief_m', 'rough')
CHANGES = ('Mat', 'Mats', 'IsoS', 'const')


def paired(case, group, model):
    a = by[(case, group, 'AniS')]['rmse_eval']
    if model == 'const':
        c = by[(case, group, 'AniS')]['rmse_const']
    else:
        c = by[(case, group, model)]['rmse_eval']
    return 100.0 * (a - c) / c


def correlations(group):
    x = {k: np.asarray([s[k] for s in SITES], dtype=float)
         for k in DESCRIPTORS}
    y = {k: np.asarray([paired(s['name'], group, k) for s in SITES],
                       dtype=float) for k in CHANGES}
    out = {}
    for xk in DESCRIPTORS:
        for yk in CHANGES:
            rho, pv = spearmanr(x[xk], y[yk])
            out['%s_vs_%s' % (xk, yk)] = dict(rho=float(rho), p=float(pv))
    return out, x, y


def wins(group, cases=None):
    cs = cases if cases is not None else SITES
    res = {}
    for m in ('Mat', 'Mats', 'IsoS'):
        v = [paired(s['name'], group, m) for s in cs]
        res[m] = dict(wins=sum(t < 0 for t in v), n=len(v),
                      median=float(statistics.median(v)),
                      min=float(min(v)), max=float(max(v)))
    return res


def clean_protocol(n=64):
    """Cross-check under the size experiment, whose calibration information
    is drawn only from the conditioning points."""
    path = os.path.join(ROOT, 'outputs', 'stage1', 'dem_size', 'raw_size.csv')
    with io.open(path, encoding='utf-8') as fh:
        rows = [r for r in csv.DictReader(fh)
                if int(r['n']) == n and r['alpha'] == '1.0']
    sites = sorted({r['site'] for r in rows})
    vals = []
    for s in sites:
        a = [float(r['rmse_eval']) for r in rows
             if r['site'] == s and r['model'] == 'AniS']
        b = [float(r['rmse_eval']) for r in rows
             if r['site'] == s and r['model'] == 'Mats']
        if a and b:
            vals.append(100.0 * (a[0] - b[0]) / b[0])
    return dict(n=n, sites=sites, paired=vals,
                wins=sum(v < 0 for v in vals), total=len(vals),
                median=float(statistics.median(vals)))


def main():
    buf = []

    def out(line=''):
        buf.append(line)
        print(line, flush=True)

    doc = dict(correlations={}, figure_annotations={}, wins={},
               clean_protocol=clean_protocol())
    for group in ('sparse', 'dense'):
        corr, x, y = correlations(group)
        doc['correlations'][group] = corr
        doc['wins'][group] = dict(all=wins(group),
                                  directional=wins(group, [
                                      s for s in SITES
                                      if s['group'] == '\u65b9\u5411\u660e\u663e']),
                                  weak=wins(group, [
                                      s for s in SITES
                                      if s['group'] == '\u65b9\u5411\u5f31']))
        out('== %s: Spearman rank correlations (n=%d windows) =='
            % (group, len(SITES)))
        out('   %-14s %-8s %8s %10s' % ('descriptor', 'change', 'rho', 'p'))
        for key, v in corr.items():
            out('   %-14s %-8s %+8.4f %10.4f'
                % (key.split('_vs_')[0], key.split('_vs_')[1],
                   v['rho'], v['p']))
        paired_only = [v['p'] for k, v in corr.items()
                       if k.split('_vs_')[1] in ('Mat', 'Mats', 'IsoS')]
        out('   smallest p among paired changes: %.4f' % min(paired_only))
        out('')

        if group == 'sparse':
            for panel, key in (('i', 'Mat'), ('j', 'Mats'),
                               ('k', 'const')):
                rho, pv = spearmanr(x['A_var_mid'], y[key])
                doc['figure_annotations'][panel] = dict(
                    rho=float(rho), p=float(pv), descriptor='A_var_mid',
                    change=key)
            out('== fig:dem_morph annotations ==')
            for panel, v in doc['figure_annotations'].items():
                out('   (%s) A vs %-6s rho=%+.4f p=%.4f'
                    % (panel, v['change'], v['rho'], v['p']))
            out('')

    out('== Win counts (descriptive; windows were selected, not sampled) ==')
    for group, g in doc['wins'].items():
        for scope, v in g.items():
            for m in ('Mat', 'Mats', 'IsoS'):
                w = v[m]
                out('   %-6s %-11s vs %-5s %d/%d median %+.2f%%'
                    % (group, scope, m, w['wins'], w['n'], w['median']))
    out('')
    cp = doc['clean_protocol']
    out('== Clean-protocol cross-check, n=%d (%s) =='
        % (cp['n'], ', '.join(cp['sites'])))
    out('   AniS vs Mats paired changes: %s'
        % ', '.join('%+.2f' % v for v in cp['paired']))
    out('   wins %d/%d, median %+.2f%%'
        % (cp['wins'], cp['total'], cp['median']))

    with io.open(os.path.join(OUT, 'dem_correlations.json'), 'w',
                 encoding='utf-8') as fh:
        json.dump(doc, fh, ensure_ascii=False, indent=1)
    with io.open(os.path.join(OUT, '_dem_correlation_check.txt'), 'w',
                 encoding='utf-8') as fh:
        fh.write('\n'.join(buf) + '\n')
    print('\nwritten outputs/stage3/dem_correlations.json')


if __name__ == '__main__':
    main()
