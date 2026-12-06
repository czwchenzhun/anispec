# -*- coding: utf-8 -*-
"""Recompute the lag-count ranges of main-manuscript table tab:sparse_n.

Supporting claim
  The lag counts printed for tab:sparse_n are recomputed on the fly from
  dem_sample_size_baseline.json with the denoising criterion of lag_effective.py.

Data sources
  Input: outputs/stage3/dem_sample_size_baseline.json;
    output: outputs/stage3/_dem_check.txt.

Running
  python scripts/stage3/check_dem_tables.py

Prerequisites and cost
  Only recomputation and printing; no result file is modified; seconds.
"""
import os, json, io, sys
import numpy as np

# lag_effective is in scripts/stage3/ alongside this script, keeping the verification chain's internal reference.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lag_effective import dem_lag_ranges, fmt_lags  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), '..', '..')
OUT = os.path.join(ROOT, 'outputs', 'stage3')
out = io.StringIO()
L = lambda *a: print(*a, file=out)
ld = lambda n: json.load(open(os.path.join(OUT, n + '.json'), encoding='utf-8'))


# ------------------------------------------------------------ sec:dem_size
try:
    S = ld('dem_sample_size_baseline')
except FileNotFoundError:
    S = []
R27 = [r for r in S if 'model' in r]
if R27:
    NS27 = sorted({int(r['n']) for r in R27})
    M27 = ('Mat1', 'Mat2', 'AniS')
    full = [r for r in R27 if r.get('split', 0) == 0]
    L('== sec:dem_size: sample-size learning curves (dem_sample_size_baseline, split=0 full curve) ==')
    L('   n levels = %s' % ' '.join(str(x) for x in NS27))
    L('   number of windows = %d  number of splits = %s' % (
        len({r['site'] for r in full}),
        sorted({r.get('split', 0) for r in R27})))
    L('   -- empirical variogram at each n (four-window mean)')
    # The n_lags in the result JSON uses weights>0 criterion, where FFT rounding
    # noise at zero-pair locations is counted as effective lags; the report instead uses the
    # denoised true number of effective lag vectors (table S7 criterion).
    LAG_FIXED = dem_lag_ranges(NS27)
    L('   lag counts recomputed with denoising per lag_effective.py (old criterion: see _lag_count_fix.md)')
    for n in NS27:
        v = [r for r in full if int(r['n']) == n]
        L('      n=%5d  lags=%s  (old criterion %d-%d)  emp_dev_ref=%.4f  '
          'const_RMSE=%.4f'
          % (n, fmt_lags(LAG_FIXED[n]),
             min(r['n_lags'] for r in v), max(r['n_lags'] for r in v),
             np.mean([r['emp_dev_ref'] for r in v]),
             np.mean([r['rmse_const'] for r in v])))
    L('   -- three models × each n: eps_ref / eps_emp / RMSE / LOOCV / tau2 (four-window mean)')
    for n in NS27:
        for m in M27:
            v = [r for r in full if int(r['n']) == n and r['model'] == m]
            if not v:
                continue
            L('      n=%5d %-5s eps_ref=%.4f eps_emp_n=%.4f '
              'eps_emp_ref=%.4f RMSE=%.4f loo=%.4f tau2=%.3f varK=%.4f'
              % (n, m, *[np.mean([r.get(k, np.nan) for r in v]) for k in
                         ('eps_ref', 'eps_emp', 'eps_emp_ref', 'rmse_eval',
                          'loocv_rmse', 'tau2', 'krig_var_mean')]))
    L('   -- dual criterion: per (window, split, n) paired improvement / absolute improvement relative to the constant-mean baseline')
    grp = {}
    for r in full:
        grp.setdefault((r['site'], int(r['n'])), {})[r['model']] = r
    for n in NS27:
        v1, v2, va = [], [], {m: [] for m in M27}
        for (s, nn), g in grp.items():
            if nn != n or len(g) < 3:
                continue
            v1.append(100 * (g['AniS']['rmse_eval'] /
                             g['Mat1']['rmse_eval'] - 1))
            v2.append(100 * (g['AniS']['rmse_eval'] /
                             g['Mat2']['rmse_eval'] - 1))
            for m in M27:
                va[m].append(100 * (g[m]['rmse_eval'] /
                                    g[m]['rmse_const'] - 1))
        L('      n=%5d  AniS-vs-Mat1 %+.1f%% (median %+.1f%%, wins %d/%d)  '
          'AniS-vs-Mat2 %+.1f%% (median %+.1f%%, wins %d/%d)'
          % (n, np.mean(v1), np.median(v1), sum(x < 0 for x in v1), len(v1),
             np.mean(v2), np.median(v2), sum(x < 0 for x in v2), len(v2)))
        L('                 relative to constant baseline: Mat1 %+.1f%%  Mat2 %+.1f%%  '
          'AniS %+.1f%%  (AniS better than baseline %d/%d)'
          % (*[np.mean(va[m]) for m in M27],
             sum(x < 0 for x in va['AniS']), len(va['AniS'])))
    # Endpoints and monotonicity (directional judgments must be recomputed)
    L('   -- endpoint changes (four-window mean, n=%d -> n=%d)' % (NS27[0], NS27[-1]))
    for m in M27:
        a = [r for r in full if int(r['n']) == NS27[0] and r['model'] == m]
        b = [r for r in full if int(r['n']) == NS27[-1] and r['model'] == m]
        if not a or not b:
            continue
        f = lambda g, k: np.mean([r[k] for r in g])
        L('      %-5s eps_ref %.4f->%.4f (%+.0f%%)  RMSE %.4f->%.4f '
          '(%+.0f%%)  tau2 %.3f->%.3f'
          % (m, f(a, 'eps_ref'), f(b, 'eps_ref'),
             100 * (f(b, 'eps_ref') / f(a, 'eps_ref') - 1),
             f(a, 'rmse_eval'), f(b, 'rmse_eval'),
             100 * (f(b, 'rmse_eval') / f(a, 'rmse_eval') - 1),
             f(a, 'tau2'), f(b, 'tau2')))
    rob = [r for r in R27 if r.get('split', 0) > 0]
    if rob:
        L('   -- extra splits (robustness, levels %s)'
          % ' '.join(str(x) for x in sorted({int(r['n']) for r in rob})))
        for n in sorted({int(r['n']) for r in rob}):
            by = {}
            for r in rob:
                if int(r['n']) != n:
                    continue
                by.setdefault((r['site'], r['split']), {})[r['model']] = r
            v1, va = [], []
            for g in by.values():
                if len(g) < 3:
                    continue
                v1.append(100 * (g['AniS']['rmse_eval'] /
                                 g['Mat1']['rmse_eval'] - 1))
                va.append(100 * (g['AniS']['rmse_eval'] /
                                 g['AniS']['rmse_const'] - 1))
            L('      n=%5d repeats=%d  AniS-vs-Mat1 median %+.1f%% (wins %d/%d)  '
              'AniS-vs-constant median %+.1f%% (better than baseline %d/%d)'
              % (n, len(v1), np.median(v1), sum(x < 0 for x in v1), len(v1),
                 np.median(va), sum(x < 0 for x in va), len(va)))

open(os.path.join(OUT, '_dem_check.txt'), 'w',
     encoding='utf-8').write(out.getvalue())
print(out.getvalue())
