# -*- coding: utf-8 -*-
"""Merging, independent verification, and summary for the dem_size group (sample size scan).

Corresponding manuscript sections
  §3.4 Table tab:sparse_n (all values for nine levels); effective lag counts are listed in the same table.

Supporting arguments
  Variogram errors under three conventions are reported side by side without conversion; the point set behind loocv_rmse changes with n,
    so values are compared only within the same level; spectral-representation and joint-calibration effects do not share a sign convention.

Data sources
  Input: STAGE1_OUT/dem_size/raw_<site>_n<n>.csv/.json and mats_<site>_n<n>.csv;
    Output: raw_size.csv, mats_all.csv, stage1_summary.md.

Usage
  python scripts/stage1/report_dem_size.py
    (for the full chain use python scripts/stage1/run_experiments.py --group dem_size --stage report)

Prerequisites and cost
  Only reads dem_size group CSVs and completes in seconds; output is also written to outputs/stage1/dem_size/.
"""
from __future__ import annotations

import csv
import glob
import io
import json
import os
import sys

# --- In-package path resolution: all paths are derived from the script location, with no machine-specific absolute paths ---
_FIT_HERE = os.path.dirname(os.path.abspath(__file__))
PKG_DIR = os.path.dirname(os.path.dirname(_FIT_HERE))   # scripts/stage1 -> package root
WS = os.environ.get('STAGE1_WORKSPACE', os.path.dirname(PKG_DIR))
ROOT = PKG_DIR
for _p in (PKG_DIR, os.path.join(PKG_DIR, 'krigax', 'src'), _FIT_HERE, WS):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import stage1_paths as P
OUT = P.for_group('dem_size')

sys.path.insert(0, WS)
import time
import numpy as np
import stage_progress as progress
import fit_kernel as K
import fit_dem_size as R45

LOGF = os.path.join(OUT, '_stage1_report_log.txt')
lines = []


def log(s=''):
    lines.append(str(s))
    with io.open(LOGF, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')


def read_csv(p):
    with io.open(p, encoding='utf-8') as f:
        return list(csv.DictReader(f))


def main():
    js, raw, mats, bad, inconsistent = {}, [], [], [], []
    for pj in sorted(glob.glob(os.path.join(OUT, 'raw_*.json'))):
        with io.open(pj, encoding='utf-8') as f:
            payload = json.load(f)
        if (payload.get('status') != 'ok'
                or payload.get('group') != 'dem_size'
                or payload.get('protocol_version') != K.PROTOCOL_VERSION):
            log('SKIP %s (status/protocol mismatch)' % os.path.basename(pj))
            continue
        key = (payload['site'], int(payload['n']))
        stem = os.path.basename(pj)[:-5]
        pc = os.path.join(OUT, stem + '.csv')
        pm = os.path.join(OUT, stem.replace('raw_', 'mats_') + '.csv')
        if not os.path.exists(pc):
            log('MISSING csv for %s' % (key,))
            continue
        rows = read_csv(pc)
        if len(rows) != 8:
            inconsistent.append((key, 'rows', len(rows)))
        raw += rows
        if os.path.exists(pm):
            mats += read_csv(pm)
        js[key] = payload
    if not raw:
        log('nothing to report')
        return
    numfields = ('eps_emp', 'eps_ref', 'emp_dev_ref', 'loss_wls',
                 'loss_joint', 'loocv_rmse', 'rmse_eval', 'rmse_const',
                 'paired_imp', 'absolute_imp', 'tau2', 'delta')
    for q in raw:
        for c in numfields:
            v = q[c]
            if v in ('', 'nan', 'NA'):
                continue
            try:
                if not np.isfinite(float(v)):
                    bad.append((q['site'], q['n'], q['model'], c, v))
            except ValueError:
                bad.append((q['site'], q['n'], q['model'], c, v))
        if q['calib'] != K.CALIB_OF[q['model']]:
            inconsistent.append((q['site'], q['n'], q['model'], 'calib'))
        if abs(float(q['delta']) - K.DELTA) > 1e-12:
            inconsistent.append((q['site'], q['n'], q['model'], 'delta'))
        if q['model'] in ('Mats', 'Mats_prime'):
            if int(q['K_selected']) not in range(2, 7):
                inconsistent.append((q['site'], q['n'], q['model'], 'K'))
    log('tasks=%d rows=%d cols=%d mats=%d non-finite=%d inconsistent=%d' %
        (len(js), len(raw), len(raw[0]), len(mats), len(bad),
         len(inconsistent)))

    with io.open(os.path.join(OUT, 'raw_size.csv'), 'w',
                 encoding='utf-8', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=R45.FIELDS45, lineterminator='\n')
        wr.writeheader()
        for q in raw:
            wr.writerow(q)
    if mats:
        with io.open(os.path.join(OUT, 'mats_all.csv'), 'w',
                     encoding='utf-8', newline='') as f:
            wr = csv.DictWriter(f, fieldnames=list(mats[0]),
                                lineterminator='\n')
            wr.writeheader()
            for q in mats:
                wr.writerow(q)

    sites = sorted(set(k[0] for k in js))
    ns = sorted(set(k[1] for k in js))
    by = {}
    for q in raw:
        by[(q['site'], int(q['n']), q['model'])] = q
    L = []
    def add_line(text=''):
        L.append(str(text))
    add_line('# dem_size group - data-layer summary of the sample size scan')
    add_line('')
    add_line('> 2026-11-19. v2 equal-budget convention; nested conditioning points + fixed evaluation set protocol, '
      'which is **not source-identical** to the per-field independent splits used in the other groups, so absolute values cannot be compared across groups.')
    add_line('')
    add_line('## 1. Coverage and verification')
    add_line('')
    add_line('- Completed (window, n) tasks: %d; windows: %s; n levels: %s.' %
      (len(js), ', '.join(sites), ', '.join(str(v) for v in ns)))
    add_line('- Raw table: %d rows x %d columns; per-K candidates: %d rows; non-finite: %d; '
      'protocol inconsistencies: %d.' %
      (len(raw), len(raw[0]), len(mats), len(bad), len(inconsistent)))
    add_line('- At every n, evaluation and conditioning points are disjoint (asserted per task by the runner); '
      'fixed evaluation set `rng_e=9000+si`, nested prefix `2027+100*split`.')
    add_line('')
    add_line('## 2. Fixed-evaluation-set RMSE (mean over four windows, lower is better)')
    add_line('')
    add_line('| n | ' + ' | '.join(K.MODEL_ORDER) + ' | constant baseline | effective lags |')
    add_line('|---|' + '---|' * (len(K.MODEL_ORDER) + 2))
    for n in ns:
        have = [s for s in sites if (s, n) in js]
        vals = {}
        for m in K.MODEL_ORDER:
            v = [float(by[(s, n, m)]['rmse_eval']) for s in have]
            vals[m] = float(np.mean(v)) if v else float('nan')
        rc = [float(by[(s, n, 'Mat')]['rmse_const']) for s in have]
        nl = [int(by[(s, n, 'Mat')]['n_lags']) for s in have]
        add_line('| %d | %s | %.5f | %d–%d |' %
          (n, ' | '.join('%.5f' % vals[m] for m in K.MODEL_ORDER),
           float(np.mean(rc)), min(nl), max(nl)))
    add_line('')
    add_line('## 3. Variogram errors under three conventions (mean over four windows, no conversion)')
    add_line('')
    add_line('| n | emp_dev_ref (noise floor) | ' +
      ' | '.join('%s eps_emp / eps_ref' % m for m in K.MODEL_ORDER) + ' |')
    add_line('|---|' + '---|' * (len(K.MODEL_ORDER) + 1))
    for n in ns:
        have = [s for s in sites if (s, n) in js]
        nd = float(np.mean([float(by[(s, n, 'Mat')]['emp_dev_ref'])
                            for s in have]))
        cells = []
        for m in K.MODEL_ORDER:
            e1 = float(np.mean([float(by[(s, n, m)]['eps_emp'])
                                for s in have]))
            e2 = float(np.mean([float(by[(s, n, m)]['eps_ref'])
                                for s in have]))
            cells.append('%.4f / %.4f' % (e1, e2))
        add_line('| %d | %.4f | %s |' % (n, nd, ' | '.join(cells)))
    add_line('')
    add_line('## 4. K values of Mats / Mats′ at each n (checkable window by window)')
    add_line('')
    add_line('| n | window | K selected by Mats | K selected by Mats′ |')
    add_line('|---|---|---|---|')
    for n in ns:
        for s in sites:
            if (s, n) not in js:
                continue
            add_line('| %d | %s | %s | %s |' %
              (n, s, by[(s, n, 'Mats')]['K_selected'],
               by[(s, n, 'Mats_prime')]['K_selected']))
    add_line('')
    add_line('## 5. Signs and interpretation')
    add_line('')
    add_line('- `eps_emp` uses the weights w_n at that n (in-sample representational ability); `eps_ref` uses fixed '
      'w_ref against the full-window reference variogram (the same yardstick across n); `emp_dev_ref` is the noise floor '
      'of the empirical variogram itself. The three have different denominators/references and are neither added nor converted by division.')
    add_line('- The leave-one-out point set behind `loocv_rmse` changes with n, so absolute values **cannot be compared across n**.')
    add_line('- All decisions return to the absolute accuracy of `rmse_eval` on the fixed evaluation set; '
      '`paired_imp` / `absolute_imp` are relative changes in RMSE (negative = more accurate).')
    add_line('')
    with io.open(os.path.join(OUT, 'stage1_summary.md'), 'w',
                 encoding='utf-8') as f:
        f.write('\n'.join(L) + '\n')
    log('wrote raw_size.csv | mats_all.csv | stage1_summary.md')


if __name__ == '__main__':
    progress.emit('dem_size summary started: reading per-level raw CSVs and recomputing the sample size long-form table')
    t0 = time.time()
    main()
    progress.emit('dem_size summary complete in %s -> raw_size.csv / '
                  'mats_all.csv / stage1_summary.md'
                  % progress.duration(time.time() - t0))
